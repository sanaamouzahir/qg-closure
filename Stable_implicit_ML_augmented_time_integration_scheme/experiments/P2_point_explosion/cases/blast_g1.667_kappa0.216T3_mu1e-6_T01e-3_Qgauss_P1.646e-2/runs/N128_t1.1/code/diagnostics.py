"""P2 lane Q10_128 (lane Q10 = baseline C3_mu1em6 + sustained Gaussian heat source, 128^3, t_end 1.1, restart-chained):
post-processing diagnostics (P2_SPEC.md sec. 8).

Q10_128 vs lane Q10's diagnostics.py (old path ../Q10/diagnostics.py, pre-2026-09-25): the h5 index spans EVERY segment directory <run-dir>/output/*/domain (restart chaining
writes one JAX-Fluids case folder per segment; equal times = the bitwise-identical forced output at a restart,
first one kept), and summary.json carries run_meta["segments"] (seam checks) plus the per-step budget residual
at every seam row and the first row after it.

Q10 additions vs the baseline diagnostics:
- SOURCE ENERGY BUDGET per output: E_injected = P_discrete * t, residual = E_total(t) - E_total(0) - P_discrete t,
  relative to P_discrete t (threshold 1e-6; mandatory check).  P_discrete from run_meta (JAX-Fluids' own source
  buffer) and recomputed here in numpy from the literal Q0 and 2 s^2 of run_meta["source"] (cross-check).
  Also per STEP from steps.csv E_total (max |residual|/(P t) over all steps).
- Shock-radius power-law fit R = A t^n (log-log least squares) of the pressure-jump and max(-drho/dr) axis radii,
  windows t >= 0.3 and t >= 0.6 (driven regime: P t >> E0 for t >> E0/P = 0.12), outputs whose 6 axis p-jump
  flags are all 'ok' only; reference: constant-power blast R = xi (P t^3/rho0)^(1/5), n = 0.6; the dimensionless
  xi = R/(P t^3/rho0)^(1/5) is reported per output.
- ts_energy_budget.png (energy split + injected energy) and ts_shock_radius_loglog.png.

Pure numpy / h5py / matplotlib (Agg); scipy.ndimage and scikit-image are optional.  NO jax import.

Usage (layout v2: cwd = <run>/code; --run-dir relative to this script's folder, or absolute; .. = run root):
  python diagnostics.py --run-dir ..

Reads  <run-dir>/setup/run_meta.json, tables/{steps.csv, wall_steps.csv, timing.json}, snapshots/cons_t*.npy (+ .json)
and the JAX-Fluids h5 outputs (run_meta["h5_dir"] if it exists, else <run-dir>/output/*/domain).
Writes <run-dir>/tables/: diagnostics.csv (one row per output time), fronts.csv (per-ray radii),
radial_profiles_t<t>.csv, summary.json; PNGs directly to <run-dir>/plots/lane_diagnostics_png/ (PNG only).

Contract / conventions (all repeated in summary.json["conventions"]):
- Field source: the conservative .npy snapshots (5,N,N,N) float64, interior only.  Primitives:
  v = m/rho, p = (gamma-1)(E - 0.5 rho |v|^2), T = p/(rho R), c = sqrt(gamma R T).
- Population for every field max/min/sum: ALL N^3 interior cells (periodic box [0,1]^3, cell centres
  (i+0.5)/N) unless a quantity says otherwise (axis lines, rays, shells).
- Independent cross-checks (L008): (i) h5 temperature (JAX-Fluids' own EOS buffer, a different code path
  from T = p/(rho R) above) vs our T at every output; (ii) field-derived dt limits vs the step recorder's
  limits (computed on-device from the live buffers during the run) and vs JAX-Fluids' own dt (dt_next);
  (iii) own trilinear sampler vs scipy.ndimage.map_coordinates on the rays at the first output.
- Non-finite (or non-positive rho/p) fields at an output: row status "nonfinite"/"nonpositive", scalars
  NaN, output skipped, script continues (L018).  Every float in summary.json passes np.isfinite; others
  are written as null and listed in "null_fields" (L016).
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import ndimage as _ndi
except Exception:                                   # optional
    _ndi = None

HERE = os.path.dirname(os.path.abspath(__file__))
# Layout v2 (restructure 2026-09-25): this file lives in <run>/code/; RUN_ROOT = <run> holds setup/ (case +
# numerical JSONs, run_meta/conversion), tables/, snapshots/, output/ (JAX-Fluids h5), plots/, logs/.
RUN_ROOT = os.path.dirname(HERE)
DPI = 150
FIELD_INTERPOLATION = "gaussian"                    # every field canvas (imshow); user order 2026-09-25
RHO0, T0 = 1.0, 1.0e-3                              # background (P2_SPEC sec. 3)
T_FRONT = 0.1                                       # thermal front level = 100 T0 (sec. 8.3)
RHO_ISO = 2.0                                       # shock iso-surface level (sec. 8.6)
SLICE_TIMES = (0.1, 0.5, 1.0)
PROFILE_TIMES = (0.5, 1.0)
ISO_TIME = 0.5
EXPECTED_FIRST_DT = {64: 8.48e-5, 128: 2.12e-5}     # P2_SPEC sec. 6, heat_cp limit (the source does not enter dt)
TOL_BUDGET = 1.0e-6                                 # source energy budget residual / (P t), lane Q10 spec
FIT_WINDOWS = (0.3, 0.6)                            # shock-radius fit windows t >= value
TOL_DT = 1.0e-9                                     # consistency-flag threshold (relative)
TOL_T_H5 = 1.0e-10                                  # h5 temperature vs p/(rho R), relative
TOL_TIME_MATCH = 1.0e-12                            # snapshot t vs steps.csv t, relative to max(1,t)
EPS = np.finfo(np.float64).eps

CSV_COLS = [
    "t", "status", "step_row", "cum_steps",
    # 1. stiffness
    "max_alpha_cv", "max_alpha_cp", "lambda_diff_cv", "lambda_diff_cp",
    "lambda_ac_axissum", "lambda_ac_3vmag", "ratio_cv_over_ac_3vmag", "ratio_cp_over_ac_3vmag",
    "ratio_cv_over_ac_axissum", "ratio_cp_over_ac_axissum",
    "r_alpha_cv_max", "rho_at_alpha_cv_max", "T_at_alpha_cv_max",
    "r_ac_axissum_max", "rho_at_ac_axissum_max", "T_at_ac_axissum_max",
    "r_ac_3vmag_max", "rho_at_ac_3vmag_max", "T_at_ac_3vmag_max",
    # 2. dt limits + consistency
    "dt_acoustic", "dt_viscous", "dt_heat_cp", "dt_heat_cv", "dt_field_min", "binding_field",
    "dt_next_steps", "dt_used_next_row", "binding_next_steps", "dtmin_recorder",
    "relerr_field_vs_recorder", "relerr_field_vs_dt_next", "relerr_dt_next_vs_dt_used_next",
    "floor_dt_used_cancellation",
    "n_interp_lim_interval", "n_flux_lim_interval", "n_interp_lim_cum", "n_flux_lim_cum",
    "min_rho_stages_interval", "min_p_stages_interval", "n_steps_interval",
    "wall_step_mean_interval_step_ge10", "n_wall_interval_step_ge10",
    # 3. flow
    "max_mach", "max_vmag", "max_T", "r_max_T", "max_T_at_centre", "min_rho", "r_min_rho",
    "min_p", "max_p", "max_c",
    "shock_r_absgrad_axis_mean", "shock_r_neggrad_axis_mean", "shock_r_pjump_axis_mean", "thermal_r_axis_mean",
    "E_thermal", "E_kinetic", "E_total", "E_thermal_minus_bg", "identity_relerr_Eth_plus_Ek_vs_Etot",
    "E_injected_Pt", "E_budget_residual_abs", "E_budget_residual_rel_Pt", "E_kinetic_over_E_added",
    "xi_pjump", "xi_neggrad",
    # 4. conservation
    "mass", "momx", "momy", "momz", "mass_rel", "momx_over_mass0", "momy_over_mass0", "momz_over_mass0",
    "E_total_rel",
    # 7. sphericity (14 rays)
    "sph_thermal_maxmin", "sph_shock_absgrad_maxmin", "sph_shock_neggrad_maxmin", "sph_shock_rhopeak_maxmin", "sph_pjump_maxmin",
    # h5 cross-check
    "h5_found", "h5_has_T", "h5_max_abs_dT", "h5_max_rel_dT", "h5_max_abs_drho", "h5_max_abs_dp",
    "h5_max_abs_dv",
]
FRONT_COLS = ["t", "source", "ray", "quantity", "radius", "flag"]


# ============================================================================= inputs
def resolve_run_dir(arg):
    return arg if os.path.isabs(arg) else os.path.normpath(os.path.join(HERE, arg))


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def load_meta(run_dir):
    meta = load_json(os.path.join(run_dir, "setup", "run_meta.json"))
    m = {k: float(meta[k]) for k in ("gamma", "R", "cv", "cp", "mu", "kappa0", "dt0")}
    m["N"] = int(meta["N"])
    m["limits_t0"] = {k: float(v) for k, v in meta["limits_t0"].items()}
    m["status"] = str(meta.get("status", "missing"))
    m["t_final"] = float(meta["t_final"]) if "t_final" in meta else np.nan
    m["n_steps_meta"] = int(meta["n_steps"]) if "n_steps" in meta else None
    m["commit"] = meta.get("commit")
    m["positivity"] = meta.get("positivity")
    m["lane"] = meta.get("lane", "Q10_128")
    m["segments"] = meta.get("segments", [])
    m["source"] = meta["source"]                    # KeyError = hard fail (L010/L011): Q10 needs the source record
    m["P"] = float(meta["source"]["P_discrete_jaxfluids"])
    m["E_total_t0_meta"] = float(meta["E_total_t0"])
    m["h5_dir_meta"] = meta.get("h5_dir")
    return m


def load_cfl():
    """CFL from the lane's numerical_setup.json (the file run_pilot reads); 0.5 fallback is recorded."""
    p = os.path.join(RUN_ROOT, "setup", "numerical_setup.json")
    try:
        return float(load_json(p)["conservatives"]["time_integration"]["CFL"]), p
    except Exception as e:                           # noqa: BLE001
        return 0.5, f"fallback 0.5 ({type(e).__name__}: {p})"


def load_steps(run_dir):
    num = ["step", "t", "dt_used", "dt_next", "n_interp_lim", "n_flux_lim", "min_rho_stages", "min_p_stages",
           "max_T", "min_rho", "max_alpha_cv", "max_alpha_cp", "max_sum_uc", "max_nu",
           "dtlim_acoustic", "dtlim_viscous", "dtlim_heat_cp", "dtlim_heat_cv", "E_total"]
    cols = {c: [] for c in num}
    binding = []
    with open(os.path.join(run_dir, "tables", "steps.csv"), newline="") as fh:
        rd = csv.DictReader(fh)
        miss = [c for c in num + ["binding_next"] if c not in (rd.fieldnames or [])]
        if miss:
            raise KeyError(f"steps.csv missing columns {miss}")
        for row in rd:
            for c in num:
                try:
                    cols[c].append(float(row[c]))
                except (TypeError, ValueError):
                    cols[c].append(np.nan)
            binding.append((row["binding_next"] or "").strip())
    out = {c: np.asarray(v, dtype=np.float64) for c, v in cols.items()}
    out["binding_next"] = np.asarray(binding, dtype=object)
    return out


def load_walls(run_dir):
    p = os.path.join(run_dir, "tables", "wall_steps.csv")
    if not os.path.exists(p):
        return {}
    w = {}
    with open(p, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                w[int(float(row["step"]))] = float(row["wall_step_s"])
            except (TypeError, ValueError, KeyError):
                pass
    return w


def list_snapshots(run_dir):
    files = glob.glob(os.path.join(run_dir, "snapshots", "cons_t*.npy"))
    if not files:
        raise FileNotFoundError(f"no snapshots/cons_t*.npy in {run_dir}")
    items = []
    for f in files:
        side = f[:-4] + ".json"
        if os.path.exists(side):
            t, src = float(load_json(side)["t"]), "sidecar"
        else:
            t, src = float(re.search(r"cons_t([-+0-9.eE]+)\.npy$", f).group(1)), "filename(6 decimals)"
        items.append((t, f, src))
    items.sort(key=lambda it: it[0])
    return items


def find_h5_dir(run_dir, meta):
    """Q10_128: all segment directories (restart chaining), sorted = segment order (name, name-1, name-2, ...)."""
    cands = sorted(glob.glob(os.path.join(run_dir, "output", "*", "domain")),
                   key=lambda d: (len(os.path.dirname(d)), os.path.dirname(d)))
    if cands:
        return cands, "glob <run-dir>/output/*/domain (all segments)"
    return None, "not found"


def index_h5(h5_dirs):
    out = {}
    if not h5_dirs:
        return out
    for f in [g for d in h5_dirs for g in sorted(glob.glob(os.path.join(d, "data_*.h5")))]:
        try:
            with h5py.File(f, "r") as h:
                t = float(h["time"][()])
        except Exception:                            # noqa: BLE001
            continue
        out.setdefault(t, f)
    return out


def h5_for_time(h5_index, t):
    for th, f in h5_index.items():
        if abs(th - t) <= TOL_TIME_MATCH * max(1.0, abs(t)):
            return th, f
    return None, None


def read_h5(path):
    """JAX-Fluids hdf5_writer stores buffer.T -> .T on read (same convention as run_pilot.read_h5_prim)."""
    with h5py.File(path, "r") as h:
        d = {"rho": np.asarray(h["primitives/density"][()], dtype=np.float64).T,
             "vel": np.asarray(h["primitives/velocity"][()], dtype=np.float64).T,
             "p": np.asarray(h["primitives/pressure"][()], dtype=np.float64).T}
        d["T"] = (np.asarray(h["primitives/temperature"][()], dtype=np.float64).T
                  if "primitives/temperature" in h else None)
    return d


# ============================================================================= geometry
def cell_centres(N):
    return (np.arange(N, dtype=np.float64) + 0.5) / N


def radius_of(idx, N):
    x = (np.asarray(idx, dtype=np.float64) + 0.5) / N - 0.5
    return float(np.sqrt(np.sum(x ** 2)))


def axis_lines(f):
    """Line through the centre (0.5,0.5,0.5) along each axis, sampled at the N cell centres.
    Even N: the centre lies on a cell corner, so the line is the mean of the 2x2 cell rows adjacent to it
    in the two transverse directions (= the trilinear value exactly on the axis).  Odd N: row N//2."""
    N = f.shape[0]
    m = N // 2
    sl = slice(m - 1, m + 1) if N % 2 == 0 else slice(m, m + 1)
    return {"x": f[:, sl, sl].mean(axis=(1, 2)),
            "y": f[sl, :, sl].mean(axis=(0, 2)),
            "z": f[sl, sl, :].mean(axis=(0, 1))}


def split_rays(line, N):
    """(+ray, -ray) as (r, values) with r = |x_i - 0.5| at cell centres, increasing outward."""
    x = cell_centres(N)
    pos = x >= 0.5
    neg = x <= 0.5
    rp, vp = x[pos] - 0.5, line[pos]
    rn, vn = (0.5 - x[neg])[::-1], line[neg][::-1]
    return (rp, vp), (rn, vn)


def outer_crossing(r, f, level):
    """Outermost radius where f >= level, linearly interpolated to the f == level crossing.
    Returns (radius, flag): flag 'ok' | 'none' (never reaches level) | 'edge' (still >= level at ray end)."""
    above = np.nonzero(f >= level)[0]
    if above.size == 0:
        return np.nan, "none"
    j = int(above.max())
    if j == len(f) - 1:
        return float(r[-1]), "edge"
    f0, f1 = f[j], f[j + 1]
    return float(r[j] + (f0 - level) / (f0 - f1) * (r[j + 1] - r[j])), "ok"


def argmax_radius(r, g):
    return float(r[int(np.argmax(g))])


def maxslope_radius(r, f, sign):
    """Rays: radius of the max of sign*df/dr using forward differences at segment midpoints.  Trilinear samples
    are piecewise linear between cell centres, so several consecutive differences tie; the radius is the mean
    midpoint of the contiguous tied run around the argmax (no first-index bias)."""
    d = sign * np.diff(f) / np.diff(r)
    rm = 0.5 * (r[1:] + r[:-1])
    j = int(np.argmax(d))
    thr = d[j] - 1e-9 * abs(d[j])
    lo, hi = j, j
    while lo > 0 and d[lo - 1] >= thr:
        lo -= 1
    while hi < len(d) - 1 and d[hi + 1] >= thr:
        hi += 1
    return float(np.mean(rm[lo:hi + 1]))


def trilinear(f, q):
    """Own trilinear sampler; q = (3, M) fractional INDEX coordinates, clamped to [0, N-1]."""
    N = f.shape[0]
    q = np.clip(q, 0.0, N - 1.0)
    i0 = np.minimum(np.floor(q).astype(np.int64), N - 2)
    w = q - i0
    out = np.zeros(q.shape[1])
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                wt = ((w[0] if a else 1 - w[0]) * (w[1] if b else 1 - w[1]) * (w[2] if c else 1 - w[2]))
                out += wt * f[i0[0] + a, i0[1] + b, i0[2] + c]
    return out


def sample(f, q):
    if _ndi is not None:
        return _ndi.map_coordinates(f, q, order=1, mode="nearest")
    return trilinear(f, q)


RAY_DIRS = ([("+x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+y", (0, 1, 0)), ("-y", (0, -1, 0)),
             ("+z", (0, 0, 1)), ("-z", (0, 0, -1))]
            + [(f"d{'+' if a > 0 else '-'}{'+' if b > 0 else '-'}{'+' if c > 0 else '-'}", (a, b, c))
               for a in (1, -1) for b in (1, -1) for c in (1, -1)])


def ray_geometry(N):
    dx = 1.0 / N
    geo = []
    for name, d in RAY_DIRS:
        u = np.asarray(d, dtype=np.float64)
        u /= np.linalg.norm(u)
        rmax = (0.5 - 0.5 * dx) / np.max(np.abs(u))      # stay inside the cell-centre hull
        r = np.arange(0.0, rmax + 1e-12, dx / 4.0)
        q = (0.5 + r[None, :] * u[:, None]) * N - 0.5       # fractional index coordinates
        geo.append((name, r, q))
    return geo


# ============================================================================= per-output physics
def primitives(cons, ph):
    rho = cons[0]
    v = cons[1:4] / rho
    ke = 0.5 * rho * np.sum(v ** 2, axis=0)
    p = (ph["gamma"] - 1.0) * (cons[4] - ke)
    T = p / (rho * ph["R"])
    return rho, v, p, T, ke


def output_row(t, cons, ph, geo):
    """All per-output field quantities.  Returns (row dict, per-ray front records, prim tuple) or status."""
    row = {}
    if not np.all(np.isfinite(cons)):
        return {"status": "nonfinite"}, [], None
    rho, v, p, T, ke = primitives(cons, ph)
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(T))):
        return {"status": "nonfinite"}, [], None
    if rho.min() <= 0.0 or p.min() <= 0.0:
        row = {"status": "nonpositive", "min_rho": float(rho.min()), "min_p": float(p.min())}
        return row, [], None
    N, dx, CFL = ph["N"], ph["dx"], ph["CFL"]
    g, R = ph["gamma"], ph["R"]
    vol = dx ** 3
    c = np.sqrt(g * R * T)
    vmag = np.sqrt(np.sum(v ** 2, axis=0))
    kap = ph["kappa0"] * T ** 3
    a_cv = kap / (rho * ph["cv"])
    a_cp = kap / (rho * ph["cp"])
    suc = np.sum(np.abs(v), axis=0) + 3.0 * c          # sum_i (|v_i| + c), per cell
    vc = vmag + c
    row["status"] = "ok"

    def at(arr, fn):
        i = np.unravel_index(int(fn(arr)), arr.shape)
        return i, radius_of(i, N), float(rho[i]), float(T[i])

    # --- 1. stiffness
    row["max_alpha_cv"], row["max_alpha_cp"] = float(a_cv.max()), float(a_cp.max())
    row["lambda_diff_cv"] = 12.0 * row["max_alpha_cv"] / dx ** 2
    row["lambda_diff_cp"] = 12.0 * row["max_alpha_cp"] / dx ** 2
    row["lambda_ac_axissum"] = float(suc.max()) / dx
    row["lambda_ac_3vmag"] = 3.0 * float(vc.max()) / dx
    for k in ("cv", "cp"):
        row[f"ratio_{k}_over_ac_3vmag"] = row[f"lambda_diff_{k}"] / row["lambda_ac_3vmag"]
        row[f"ratio_{k}_over_ac_axissum"] = row[f"lambda_diff_{k}"] / row["lambda_ac_axissum"]
    _, row["r_alpha_cv_max"], row["rho_at_alpha_cv_max"], row["T_at_alpha_cv_max"] = at(a_cv, np.argmax)
    _, row["r_ac_axissum_max"], row["rho_at_ac_axissum_max"], row["T_at_ac_axissum_max"] = at(suc, np.argmax)
    _, row["r_ac_3vmag_max"], row["rho_at_ac_3vmag_max"], row["T_at_ac_3vmag_max"] = at(vc, np.argmax)

    # --- 2. field-derived dt limits (CFL included), same formulas as run_pilot.StepRecorder
    row["dt_acoustic"] = CFL * dx / float(suc.max())
    row["dt_viscous"] = CFL * (3.0 / 14.0) * dx ** 2 / float(np.max(ph["mu"] / rho))
    row["dt_heat_cp"] = CFL * 0.1 * dx ** 2 / row["max_alpha_cp"]
    row["dt_heat_cv"] = CFL * 0.1 * dx ** 2 / row["max_alpha_cv"]
    lim = {"acoustic": row["dt_acoustic"], "viscous": row["dt_viscous"], "heat_cp": row["dt_heat_cp"]}
    row["binding_field"] = min(lim, key=lim.get)
    row["dt_field_min"] = lim[row["binding_field"]]

    # --- 3. flow
    row["max_mach"] = float(np.max(vmag / c))
    row["max_vmag"] = float(vmag.max())
    row["max_c"] = float(c.max())
    iT, row["r_max_T"], _, row["max_T"] = at(T, np.argmax)
    row["max_T_at_centre"] = bool(row["r_max_T"] <= np.sqrt(3.0) * dx / 2.0 + 1e-12)
    _, row["r_min_rho"], row["min_rho"], _ = at(rho, np.argmin)
    row["min_p"], row["max_p"] = float(p.min()), float(p.max())
    row["E_thermal"] = float(np.sum(p) / (g - 1.0) * vol)
    row["E_kinetic"] = float(np.sum(ke) * vol)
    row["E_total"] = float(np.sum(cons[4]) * vol)
    row["E_thermal_minus_bg"] = row["E_thermal"] - ph["E_bg"]
    row["identity_relerr_Eth_plus_Ek_vs_Etot"] = abs(row["E_thermal"] + row["E_kinetic"] - row["E_total"]) \
        / abs(row["E_total"])
    # source budget (Q10): E(t) - E(0) == P t
    row["E_injected_Pt"] = ph["P"] * t
    row["E_budget_residual_abs"] = row["E_total"] - ph["E_total_t0_meta"] - ph["P"] * t
    row["E_budget_residual_rel_Pt"] = row["E_budget_residual_abs"] / (ph["P"] * t) if t > 0 else np.nan
    e_added = row["E_total"] - ph["E_bg"]           # blast E0 + injected energy (background excluded)
    row["E_kinetic_over_E_added"] = row["E_kinetic"] / e_added

    # axis lines (cell centres) -- shock radius (max |drho/dr|, p = 2 p0 crossing), thermal front
    fronts = []
    lr, lp, lT = axis_lines(rho), axis_lines(p), axis_lines(T)
    acc = {"shock_absgrad": [], "shock_neggrad": [], "pjump": [], "thermal": []}
    xc = cell_centres(N)
    for ax in "xyz":
        grad = np.gradient(lr[ax], dx)                       # d rho / dx along the line
        drdr = np.where(xc >= 0.5, grad, -grad)              # d rho / dr (r = |x - 0.5|)
        for sgn, (rays_r, rays_g, rays_p, rays_T) in zip(
                "+-", zip(split_rays(lr[ax], N), split_rays(drdr, N), split_rays(lp[ax], N),
                          split_rays(lT[ax], N))):
            r = rays_r[0]
            rs = argmax_radius(r, np.abs(rays_g[1]))
            rn = argmax_radius(r, -rays_g[1])
            rpj, fpj = outer_crossing(r, rays_p[1], 2.0 * ph["p0"])
            rth, fth = outer_crossing(r, rays_T[1], T_FRONT)
            for q, val, fl in (("shock_absgrad", rs, "ok"), ("shock_neggrad", rn, "ok"), ("pjump", rpj, fpj),
                               ("thermal", rth, fth)):
                acc[q].append(val)
                fronts.append({"t": t, "source": "axis_line", "ray": f"{sgn}{ax}", "quantity": q,
                               "radius": val, "flag": fl})
    row["shock_r_absgrad_axis_mean"] = float(np.mean(acc["shock_absgrad"]))
    row["shock_r_neggrad_axis_mean"] = float(np.mean(acc["shock_neggrad"]))
    row["shock_r_pjump_axis_mean"] = float(np.mean(acc["pjump"]))
    row["thermal_r_axis_mean"] = float(np.mean(acc["thermal"]))
    row["_pjump_axis_flags_ok"] = all(f["flag"] == "ok" for f in fronts
                                      if f["source"] == "axis_line" and f["quantity"] == "pjump")
    scale = (ph["P"] * t ** 3 / RHO0) ** 0.2 if t > 0 else np.nan
    row["xi_pjump"] = row["shock_r_pjump_axis_mean"] / scale if t > 0 else np.nan
    row["xi_neggrad"] = row["shock_r_neggrad_axis_mean"] / scale if t > 0 else np.nan

    # --- 7. sphericity on 14 rays (trilinear, step dx/4)
    ray_rad = {"thermal": [], "shock_absgrad": [], "shock_neggrad": [], "shock_rhopeak": [], "pjump": []}
    ray_axis_thermal, ray_axis_pjump = {}, {}
    for name, r, q in geo:
        sr, sp, sT = sample(rho, q), sample(p, q), sample(T, q)
        ds = np.diff(sr)
        vals = {"thermal": outer_crossing(r, sT, T_FRONT),
                "shock_absgrad": (maxslope_radius(r, sr, 1.0 if np.max(ds) >= np.max(-ds) else -1.0), "ok"),
                "shock_neggrad": (maxslope_radius(r, sr, -1.0), "ok"),
                "shock_rhopeak": (argmax_radius(r, sr), "ok"),
                "pjump": outer_crossing(r, sp, 2.0 * ph["p0"])}
        for qn, (val, fl) in vals.items():
            ray_rad[qn].append(val)
            fronts.append({"t": t, "source": "ray_trilinear", "ray": name, "quantity": qn,
                           "radius": val, "flag": fl})
        if not name.startswith("d"):
            ray_axis_thermal[name] = vals["thermal"][0]
            ray_axis_pjump[name] = vals["pjump"][0]
    for qn, col in (("thermal", "sph_thermal_maxmin"), ("shock_absgrad", "sph_shock_absgrad_maxmin"),
                    ("shock_neggrad", "sph_shock_neggrad_maxmin"),
                    ("shock_rhopeak", "sph_shock_rhopeak_maxmin"), ("pjump", "sph_pjump_maxmin")):
        a = np.asarray(ray_rad[qn], dtype=np.float64)
        row[col] = float(a.max() / a.min()) if np.all(np.isfinite(a)) and a.min() > 0 else np.nan
    # L003: axis rays (trilinear) must reproduce the axis-line crossings (both piecewise linear in the
    # same cell-centre values; differ only if a crossing lies within dx/2 of the centre)
    ax_line = {f["ray"]: f["radius"] for f in fronts if f["source"] == "axis_line" and f["quantity"] == "thermal"}
    ax_line_p = {f["ray"]: f["radius"] for f in fronts if f["source"] == "axis_line" and f["quantity"] == "pjump"}
    d1 = [abs(ray_axis_thermal[k] - ax_line[k]) for k in ax_line
          if np.isfinite(ray_axis_thermal[k]) and np.isfinite(ax_line[k])]
    d2 = [abs(ray_axis_pjump[k] - ax_line_p[k]) for k in ax_line_p
          if np.isfinite(ray_axis_pjump[k]) and np.isfinite(ax_line_p[k])]
    row["_axis_vs_ray_front_maxdiff"] = max(d1 + d2) if (d1 or d2) else np.nan

    # --- 4. conservation raw sums
    row["mass"] = float(np.sum(rho) * vol)
    row["momx"], row["momy"], row["momz"] = (float(np.sum(cons[i]) * vol) for i in (1, 2, 3))
    return row, fronts, (rho, v, p, T, vmag)


def radial_profiles(path, rho, vmag, p, T, N):
    """Shell averages over ALL cells, bins [j dx, (j+1) dx) in r = |x - centre|; bins with r_lo >= 0.5
    are incomplete shells (box corners) -- n_cells tells."""
    x = cell_centres(N) - 0.5
    r = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
    b = np.floor(r * N).astype(np.int64).ravel()
    nb = int(b.max()) + 1
    n = np.bincount(b, minlength=nb)
    means = {k: np.bincount(b, weights=f.ravel(), minlength=nb) / np.maximum(n, 1)
             for k, f in (("rho", rho), ("p", p), ("vmag", vmag), ("T", T))}
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["r_lo", "r_hi", "r_mid", "n_cells", "rho_mean", "p_mean", "vmag_mean", "T_mean",
                    "complete_shell"])
        for j in range(nb):
            if n[j] == 0:
                continue
            w.writerow([repr(j / N), repr((j + 1) / N), repr((j + 0.5) / N), int(n[j]),
                        repr(float(means["rho"][j])), repr(float(means["p"][j])),
                        repr(float(means["vmag"][j])), repr(float(means["T"][j])), int((j + 1) / N <= 0.5)])


# ============================================================================= steps bookkeeping
def match_row(steps, t):
    if len(steps["t"]) == 0:
        return None
    d = np.abs(steps["t"] - t)
    i = int(np.argmin(d))
    return i if d[i] <= TOL_TIME_MATCH * max(1.0, abs(t)) else None


def relerr(a, b):
    if not (np.isfinite(a) and np.isfinite(b)) or b == 0:
        return np.nan
    return abs(a - b) / abs(b)


def binding_transitions(steps, init_binding):
    out, prev = [], init_binding
    for i, b in enumerate(steps["binding_next"]):
        if b != prev:
            out.append({"row": i, "step": int(steps["step"][i]), "t": float(steps["t"][i]),
                        "from": prev, "to": b})
            prev = b
    return out


# ============================================================================= plots
def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_slice(f2d, path):
    """z = 0.5 plane; f2d indexed [x, y]; raw units, data range, no text beyond axes + colorbar."""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(f2d.T, origin="lower", extent=[0, 1, 0, 1], cmap="seismic",
                   interpolation=FIELD_INTERPOLATION, aspect="equal",
                   vmin=float(f2d.min()), vmax=float(f2d.max()))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax)
    _save(fig, path)


def z_plane(f):
    N = f.shape[2]
    m = N // 2
    return 0.5 * (f[:, :, m - 1] + f[:, :, m]) if N % 2 == 0 else f[:, :, m]


def plot_iso(vol, level, path, N):
    from skimage.measure import marching_cubes
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    dx = 1.0 / N
    verts, faces, _, _ = marching_cubes(vol, level=level, spacing=(dx, dx, dx))
    verts = verts + 0.5 * dx
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    mesh = Poly3DCollection(verts[faces], alpha=0.6, linewidths=0)
    mesh.set_facecolor(plt.get_cmap("seismic")(0.85))
    ax.add_collection3d(mesh)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    _save(fig, path)
    return int(len(faces))


def _col(rows, k):
    return np.array([r.get(k, np.nan) if r.get(k) is not None else np.nan for r in rows], dtype=np.float64)


def _stride(n, cap=200000):
    return max(1, n // cap)


def plot_timeseries(out, rows, steps):
    t = _col(rows, "t")
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in ("ratio_cv_over_ac_3vmag", "ratio_cp_over_ac_3vmag"):
        y = _col(rows, k)
        ok = np.isfinite(y) & (y > 0)
        ax.plot(t[ok], y[ok], marker=".", label=k)
    ax.set_yscale("log")
    ax.set_xlabel("t")
    ax.set_ylabel("lambda_diff / lambda_ac")
    ax.legend()
    _save(fig, os.path.join(out, "ts_lambda_ratio.png"))

    n = len(steps["step"])
    if n == 0:
        return
    s = _stride(n)
    st = steps["step"][::s]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(st, steps["dt_used"][::s], lw=1, label="dt_used")
    # dtlim_* of row i are the limits of step i+1 -> plotted at step + 1
    for k in ("dtlim_acoustic", "dtlim_viscous", "dtlim_heat_cp"):
        ax.plot(st + 1, steps[k][::s], lw=1, label=k)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("dt")
    ax.legend()
    _save(fig, os.path.join(out, "ts_dt_steps.png"))

    fig, ax = plt.subplots(figsize=(6, 4))
    for k in ("E_total", "E_thermal", "E_kinetic", "E_injected_Pt"):
        ax.plot(t, _col(rows, k), marker=".", label=k)
    ax.set_xlabel("t")
    ax.set_ylabel("energy")
    ax.legend()
    _save(fig, os.path.join(out, "ts_energy_budget.png"))

    fig, ax = plt.subplots(figsize=(6, 4))
    for k in ("shock_r_pjump_axis_mean", "shock_r_neggrad_axis_mean"):
        y = _col(rows, k)
        ok = np.isfinite(y) & (y > 0) & (t > 0)
        ax.loglog(t[ok], y[ok], marker=".", label=k)
    ax.set_xlabel("t")
    ax.set_ylabel("radius")
    ax.legend()
    _save(fig, os.path.join(out, "ts_shock_radius_loglog.png"))

    fig, axs = plt.subplots(3, 1, figsize=(6, 8), sharex=True)
    for a, k, lab in zip(axs, ("max_T", "min_rho", "max_alpha_cv"), ("max T", "min rho", "max alpha_cv")):
        y = steps[k][::s]
        ok = np.isfinite(y) & (y > 0)
        a.plot(st[ok], y[ok], lw=1)
        a.set_yscale("log")
        a.set_ylabel(lab)
    axs[-1].set_xlabel("step")
    _save(fig, os.path.join(out, "ts_state_steps.png"))


# ============================================================================= output helpers
def write_csv(path, rows, cols):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r.get(c), (float, np.floating)) else r.get(c, ""))
                        for c in cols})


def to_json(v, name, null_fields):
    if isinstance(v, dict):
        return {str(k): to_json(x, f"{name}.{k}", null_fields) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_json(x, f"{name}[{i}]", null_fields) for i, x in enumerate(v)]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        if np.isfinite(v):
            return float(v)
        null_fields.append(name)
        return None
    return v


def nearest(times, target):
    return int(np.argmin(np.abs(np.asarray(times) - target)))


def check(name, value, threshold, population, extra=None):
    ok = bool(np.isfinite(value) and value <= threshold)
    d = {"name": name, "value": value, "threshold": threshold, "pass": ok, "population": population}
    if extra:
        d.update(extra)
    return d


def seam_budget_rows(steps, meta):
    """Q10_128: budget residual |E - E0 - P t|/(P t) at each seam row and the first row after it (steps.csv)."""
    out = []
    t, E, st = steps["t"], steps["E_total"], steps["step"]
    for sg in meta["segments"][1:]:
        off = int(sg["step_offset"])
        rec = {"k": sg["k"], "step_offset": off, "t_start": sg["t_start"]}
        for lab, s_ in (("seam", off), ("after", off + 1)):
            i = np.where(st == s_)[0]
            if i.size:
                i = int(i[0])
                rec[f"{lab}_step"] = s_
                rec[f"{lab}_t"] = float(t[i])
                rec[f"{lab}_dt_used"] = float(steps["dt_used"][i])
                rec[f"{lab}_budget_rel"] = float((E[i] - meta["E_total_t0_meta"] - meta["P"] * t[i]) / (meta["P"] * t[i]))
        out.append(rec)
    return out


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-root", default=None,
                    help="write tables/ and plots/lane_diagnostics_png/ under this dir instead of <run-dir> "
                         "(re-checks of an archived run; inputs stay read-only). Default: <run-dir>")
    args = ap.parse_args()
    run_dir = resolve_run_dir(args.run_dir)
    out_root = run_dir if args.out_root is None else resolve_run_dir(args.out_root)
    out = os.path.join(out_root, "tables")                                # csv/json (layout v2)
    png_out = os.path.join(out_root, "plots", "lane_diagnostics_png")     # PNG-only folder
    os.makedirs(out, exist_ok=True)
    os.makedirs(png_out, exist_ok=True)

    meta = load_meta(run_dir)
    CFL, cfl_src = load_cfl()
    N = meta["N"]
    ph = dict(meta, N=N, dx=1.0 / N, CFL=CFL)
    ph["p0"] = RHO0 * meta["R"] * T0                               # 6e-4
    ph["E_bg"] = ph["p0"] / (meta["gamma"] - 1.0) * 1.0            # 9e-4, unit box
    steps = load_steps(run_dir)
    walls = load_walls(run_dir)
    timing_p = os.path.join(run_dir, "tables", "timing.json")
    timing = load_json(timing_p) if os.path.exists(timing_p) else {}
    snaps = list_snapshots(run_dir)
    h5_dir, h5_src = find_h5_dir(run_dir, meta)
    h5_index = index_h5(h5_dir)
    geo = ray_geometry(N)
    notes, checks = [], []

    # material-constant identities (L003)
    checks.append(check("cv == R/(gamma-1)", relerr(meta["cv"], meta["R"] / (meta["gamma"] - 1.0)), 1e-12,
                        "run_meta constants"))
    checks.append(check("cp == gamma*cv", relerr(meta["cp"], meta["gamma"] * meta["cv"]), 1e-12,
                        "run_meta constants"))

    # Q10: P_discrete recomputed in numpy from the literal (independent of JAX-Fluids' buffer, L008)
    src = meta["source"]
    xcn = cell_centres(N)
    Xn, Yn, Zn = np.meshgrid(xcn, xcn, xcn, indexing="ij")
    P_np_diag = float(np.sum(float(src["Q0"]) * np.exp(-((Xn - 0.5) ** 2 + (Yn - 0.5) ** 2 + (Zn - 0.5) ** 2)
                                                        / float(src["two_s2"]))) / N ** 3)
    del Xn, Yn, Zn
    checks.append(check("P_discrete (run_meta, JAX-Fluids buffer) vs numpy recompute here", relerr(meta["P"], P_np_diag),
                        1e-12, "all N^3 cell centres"))

    times = [t for t, _, _ in snaps]
    want_slice = {nt: nearest(times, nt) for nt in SLICE_TIMES}
    want_prof = {nt: nearest(times, nt) for nt in PROFILE_TIMES}
    i_iso = nearest(times, ISO_TIME)
    ns = len(steps["t"])

    rows, fronts, iso_info, nonfinite = [], [], {}, []
    prev_t = -np.inf
    tri_check = None
    for k, (t, path, tsrc) in enumerate(snaps):
        cons = np.load(path)
        assert cons.shape == (5, N, N, N), (cons.shape, path)
        cons = cons.astype(np.float64, copy=False)
        row, fr, prim = output_row(t, cons, ph, geo)
        row["t"] = t
        # ---- step bookkeeping for (prev_t, t]
        tol = TOL_TIME_MATCH * max(1.0, abs(t))
        in_int = (steps["t"] > prev_t + tol) & (steps["t"] <= t + tol) if ns else np.zeros(0, bool)
        row["cum_steps"] = int(np.count_nonzero(steps["t"] <= t + tol)) if ns else 0
        row["n_steps_interval"] = int(np.count_nonzero(in_int))
        for c in ("n_interp_lim", "n_flux_lim"):
            row[f"{c}_interval"] = float(np.nansum(steps[c][in_int])) if ns else 0.0
            row[f"{c}_cum"] = float(np.nansum(steps[c][steps["t"] <= t + tol])) if ns else 0.0
        for c in ("min_rho_stages", "min_p_stages"):
            row[f"{c}_interval"] = float(np.nanmin(steps[c][in_int])) if row["n_steps_interval"] else np.nan
        wv = [walls[int(s)] for s in steps["step"][in_int] if int(s) >= 10 and int(s) in walls] if ns else []
        row["wall_step_mean_interval_step_ge10"] = float(np.mean(wv)) if wv else np.nan
        row["n_wall_interval_step_ge10"] = len(wv)
        prev_t = t
        # ---- dt the NEXT step uses (steps.csv) + recorder limits of this state
        if abs(t) <= tol:
            row["step_row"] = -1
            row["dt_next_steps"] = meta["dt0"]
            row["dtmin_recorder"] = min(meta["limits_t0"][q] for q in ("acoustic", "viscous", "heat_cp"))
            row["binding_next_steps"] = min(("acoustic", "viscous", "heat_cp"), key=lambda q: meta["limits_t0"][q])
            row["dt_used_next_row"] = float(steps["dt_used"][0]) if ns else np.nan
            t_next = float(steps["t"][0]) if ns else np.nan
            rec = meta["limits_t0"]
        else:
            s = match_row(steps, t)
            row["step_row"] = -2 if s is None else s
            if s is None:
                notes.append(f"output t={t!r}: no steps.csv row with t within {TOL_TIME_MATCH:g} rel")
                row["dt_next_steps"] = row["dtmin_recorder"] = row["dt_used_next_row"] = t_next = np.nan
                row["binding_next_steps"] = ""
                rec = None
            else:
                row["dt_next_steps"] = float(steps["dt_next"][s])
                rec = {q: float(steps[f"dtlim_{q}"][s]) for q in ("acoustic", "viscous", "heat_cp", "heat_cv")}
                row["dtmin_recorder"] = min(rec[q] for q in ("acoustic", "viscous", "heat_cp"))
                row["binding_next_steps"] = str(steps["binding_next"][s])
                row["dt_used_next_row"] = float(steps["dt_used"][s + 1]) if s + 1 < ns else np.nan
                t_next = float(steps["t"][s + 1]) if s + 1 < ns else np.nan
        # dt_used = t_{s+1} - t_s loses ~eps*t_{s+1} absolute -> relative floor eps*t/dt
        row["floor_dt_used_cancellation"] = (4.0 * EPS * abs(t_next) / row["dt_used_next_row"]
                                             if np.isfinite(row["dt_used_next_row"]) else np.nan)
        if row["status"] != "ok":
            nonfinite.append({"t": t, "status": row["status"], "file": os.path.basename(path)})
            print(f"t={t:.6f} {row['status'].upper()} fields -- output skipped (L018)", flush=True)
            rows.append(row)
            continue
        row["relerr_field_vs_recorder"] = relerr(row["dt_field_min"], row["dtmin_recorder"])
        row["relerr_field_vs_dt_next"] = relerr(row["dt_field_min"], row["dt_next_steps"])
        row["relerr_dt_next_vs_dt_used_next"] = relerr(row["dt_used_next_row"], row["dt_next_steps"])
        if rec is not None:
            row["_relerr_each"] = {q: relerr(row[f"dt_{q}"], rec[q]) for q in rec if f"dt_{q}" in row}
        # ---- h5 cross-check (independent T: JAX-Fluids' temperature buffer)
        th, hf = h5_for_time(h5_index, t)
        row["h5_found"] = hf is not None
        row["h5_has_T"] = False
        if hf is not None:
            rho, v, p, T, vmag = prim
            d = read_h5(hf)
            row["h5_max_abs_drho"] = float(np.max(np.abs(d["rho"] - rho)))
            row["h5_max_abs_dp"] = float(np.max(np.abs(d["p"] - p)))
            row["h5_max_abs_dv"] = float(np.max(np.abs(d["vel"] - v)))
            if d["T"] is not None:
                row["h5_has_T"] = True
                row["h5_max_abs_dT"] = float(np.max(np.abs(d["T"] - T)))
                row["h5_max_rel_dT"] = float(np.max(np.abs(d["T"] - T) / np.abs(d["T"])))
        if tsrc != "sidecar":
            notes.append(f"output t={t!r}: time parsed from filename (6 decimals; step matching may fail)")
        fronts.extend(fr)
        # ---- trilinear cross-check once (own sampler vs scipy)
        if tri_check is None and _ndi is not None:
            rho = prim[0]
            tri_check = max(float(np.max(np.abs(trilinear(rho, q) - _ndi.map_coordinates(rho, q, order=1,
                                                                                         mode="nearest"))))
                            for _, _, q in geo)
        # ---- plots / profiles on the fly (only selected outputs keep nothing in memory)
        rho, v, p, T, vmag = prim
        for nt, i in want_slice.items():
            if i == k:
                for nm, f in (("T", T), ("rho", rho), ("p", p), ("vmag", vmag)):
                    plot_slice(z_plane(f), os.path.join(png_out, f"slice_{nm}_t{nt:.1f}.png"))
        for nt, i in want_prof.items():
            if i == k:
                radial_profiles(os.path.join(out, f"radial_profiles_t{nt:.1f}.csv"), rho, vmag, p, T, N)
        if k == i_iso:
            iso_info["t_stored"] = t
            try:
                import skimage.measure  # noqa: F401
                from skimage.measure import marching_cubes  # noqa: F401
                have_sk = True
            except Exception:                           # noqa: BLE001
                have_sk = False
                iso_info["status"] = "skimage missing -- iso-surface PNGs skipped"
            if have_sk:
                for nm, lab, vol, lev in (("rho2", "rho=2", rho, RHO_ISO), ("T0.1", "T=0.1", T, T_FRONT)):
                    if not (vol.min() < lev < vol.max()):
                        iso_info[nm] = (f"{lab} iso-surface empty "
                                        f"(min = {float(vol.min())!r}, max = {float(vol.max())!r})")
                        notes.append(iso_info[nm])
                    else:
                        nf = plot_iso(vol, lev, os.path.join(png_out, f"iso_{nm}_t{ISO_TIME:.1f}.png"), N)
                        iso_info[nm] = f"plotted, {nf} triangles"
        rows.append(row)
        print(f"t={t:.6f} steps={row['cum_steps']} ratio_cv={row['ratio_cv_over_ac_3vmag']:.4g} "
              f"bind={row['binding_field']} dt_rel_err(vs dt_next)={row['relerr_field_vs_dt_next']:.2e}", flush=True)

    ok_rows = [r for r in rows if r["status"] == "ok"]
    ref = rows[0] if rows and rows[0]["status"] == "ok" else None
    for r in rows:
        if ref is None or r["status"] != "ok":
            continue
        r["mass_rel"] = (r["mass"] - ref["mass"]) / ref["mass"]
        for a in "xyz":
            r[f"mom{a}_over_mass0"] = (r[f"mom{a}"] - ref[f"mom{a}"]) / ref["mass"]
        r["E_total_rel"] = (r["E_total"] - ref["E_total"]) / ref["E_total"]
    write_csv(os.path.join(out, "diagnostics.csv"), rows, CSV_COLS)
    write_csv(os.path.join(out, "fronts.csv"), fronts, FRONT_COLS)
    plot_timeseries(png_out, rows, steps)

    # ---- consistency checks per output (L003)
    for r in ok_rows:
        pop = f"output t={r['t']!r}, all N^3 cells"
        thr_used = max(TOL_DT, r["floor_dt_used_cancellation"]) if np.isfinite(r["floor_dt_used_cancellation"]) \
            else TOL_DT
        checks.append(check("dt_field_min vs step-recorder min(dtlim) of the same state",
                            r["relerr_field_vs_recorder"], TOL_DT, pop))
        for q, e in r.get("_relerr_each", {}).items():
            checks.append(check(f"dt_{q} field vs step-recorder dtlim_{q} of the same state", e, TOL_DT, pop))
        checks.append(check("dt_field_min vs JAX-Fluids dt_next (steps.csv) of the same state",
                            r["relerr_field_vs_dt_next"], TOL_DT, pop))
        if np.isfinite(r["dt_used_next_row"]):
            checks.append(check("dt_next (steps row s) vs dt_used (row s+1)", r["relerr_dt_next_vs_dt_used_next"],
                                thr_used, pop, {"note": "threshold = max(1e-9, 4 eps t/dt) (t-subtraction floor)"}))
        else:
            checks.append({"name": "dt_next (steps row s) vs dt_used (row s+1)", "t": r["t"], "pass": None,
                           "note": "no step after this output (final state) -- not applicable"})
        checks.append(check("binding (field) == binding_next (steps.csv)",
                            0.0 if r["binding_field"] == r["binding_next_steps"] else 1.0, 0.0, pop,
                            {"field": r["binding_field"], "steps": r["binding_next_steps"]}))
        if r.get("h5_has_T"):
            checks.append(check("h5 temperature vs p/(rho R) (max rel)", r["h5_max_rel_dT"], TOL_T_H5, pop))
        checks.append(check("axis-ray (trilinear) vs axis-line front radii (thermal, p-jump), max abs",
                            r["_axis_vs_ray_front_maxdiff"], 1e-9, f"output t={r['t']!r}, 6 axis rays")
                      if np.isfinite(r["_axis_vs_ray_front_maxdiff"]) else
                      {"name": "axis-ray vs axis-line front radii", "t": r["t"], "pass": None,
                       "note": "no finite front on the axes"})
        checks.append(check("identity E_thermal + E_kinetic == sum E (rel)", r["identity_relerr_Eth_plus_Ek_vs_Etot"],
                            1e-12, pop, {"note": "identity by construction of p (round-off only)"}))
        if r["t"] > 0:
            checks.append(check("SOURCE BUDGET |E(t) - E(0) - P t| / (P t)", abs(r["E_budget_residual_rel_Pt"]),
                                TOL_BUDGET, pop))
        else:
            checks.append(check("t=0 E_total (snapshot) vs run_meta E_total_t0 (manager buffer), rel",
                                relerr(r["E_total"], meta["E_total_t0_meta"]), 1e-13, pop))
    if tri_check is not None:
        checks.append(check("own trilinear vs scipy map_coordinates (rho, 14 rays, first finite output)",
                            tri_check, 1e-12, "14 rays"))
    if ok_rows and ok_rows[0]["t"] == 0.0:
        for q in ("acoustic", "viscous", "heat_cp", "heat_cv"):
            checks.append(check(f"t=0 field dt_{q} vs run_meta limits_t0", relerr(ok_rows[0][f"dt_{q}"],
                                                                                  meta["limits_t0"][q]),
                                TOL_DT, "t=0, all N^3 cells"))
    wv_all = [walls[int(s)] for s in steps["step"] if int(s) >= 10 and int(s) in walls] if ns else []
    wall_mean = float(np.mean(wv_all)) if wv_all else np.nan
    if "wall_step_s_mean_step_ge10" in timing and timing["wall_step_s_mean_step_ge10"] is not None:
        checks.append(check("wall/step mean (steps>=10) recomputed vs timing.json",
                            relerr(wall_mean, float(timing["wall_step_s_mean_step_ge10"])), 1e-9,
                            "all steps >= 10 with a wall row"))
    if meta["n_steps_meta"] is not None:
        checks.append(check("steps.csv rows == run_meta n_steps", float(abs(ns - meta["n_steps_meta"])), 0.0,
                            "steps.csv"))
    if ns and np.isfinite(meta["t_final"]):
        checks.append(check("last steps.csv t == run_meta t_final", relerr(float(steps["t"][-1]), meta["t_final"]),
                            1e-12, "steps.csv"))
    if ns:
        checks.append(check("first-step dt_used vs run_meta dt0", relerr(float(steps["dt_used"][0]), meta["dt0"]),
                            max(TOL_DT, 4 * EPS * abs(float(steps["t"][0])) / meta["dt0"]), "step row 0"))
    # per-step source budget from the on-device E_total of every post-step state
    step_budget = {}
    if ns:
        okm = np.isfinite(steps["E_total"]) & (steps["t"] > 0)
        rs = (steps["E_total"][okm] - meta["E_total_t0_meta"] - meta["P"] * steps["t"][okm]) / (meta["P"] * steps["t"][okm])
        if rs.size:
            j = int(np.argmax(np.abs(rs)))
            step_budget = {"max_abs_rel_residual_over_steps": float(np.abs(rs[j])),
                           "at_step": int(steps["step"][okm][j]), "at_t": float(steps["t"][okm][j]),
                           "residual_rel_last_step": float(rs[-1]), "n_steps": int(rs.size),
                           "population": "every steps.csv row with t > 0; E_total = on-device interior sum"}
            checks.append(check("SOURCE BUDGET per step (steps.csv E_total), max |res|/(P t)",
                                step_budget["max_abs_rel_residual_over_steps"], TOL_BUDGET, "all steps"))
    # shock-radius power-law fits (log-log least squares)
    fits = {}
    for key in ("shock_r_pjump_axis_mean", "shock_r_neggrad_axis_mean"):
        for tmin in FIT_WINDOWS:
            sel = [r for r in ok_rows if r["t"] >= tmin - 1e-9 and np.isfinite(r.get(key, np.nan)) and r[key] > 0
                   and r.get("_pjump_axis_flags_ok", False)]
            if len(sel) >= 3:
                lt = np.log([r["t"] for r in sel])
                lr_ = np.log([r[key] for r in sel])
                A = np.vstack([lt, np.ones_like(lt)]).T
                (n_, b_), res_, _, _ = np.linalg.lstsq(A, lr_, rcond=None)
                resid = lr_ - (n_ * lt + b_)
                se = float(np.sqrt(np.sum(resid ** 2) / max(len(sel) - 2, 1) / np.sum((lt - lt.mean()) ** 2)))
                fits[f"{key}|t>={tmin}"] = {"exponent": float(n_), "exponent_stderr": se, "prefactor": float(np.exp(b_)),
                                            "n_points": len(sel), "t_range": [sel[0]["t"], sel[-1]["t"]],
                                            "max_abs_log_resid": float(np.max(np.abs(resid)))}
            else:
                fits[f"{key}|t>={tmin}"] = {"n_points": len(sel), "note": "fewer than 3 usable outputs"}
    n_fail = sum(1 for c in checks if c.get("pass") is False)

    # ---- headline numbers
    def best(key, fn):
        cand = [(r[key], r["t"]) for r in ok_rows if np.isfinite(r.get(key, np.nan))]
        if not cand:
            return {"value": np.nan, "t": np.nan}
        v, t = fn(cand, key=lambda x: x[0])
        return {"value": v, "t": t}

    init_bind = min(("acoustic", "viscous", "heat_cp"), key=lambda q: meta["limits_t0"][q])
    trans = binding_transitions(steps, init_bind) if ns else []
    heat_rows = np.nonzero(steps["binding_next"] == "heat_cp")[0] if ns else np.zeros(0, int)
    heat_info = {"initial_binding_t0_from_run_meta": init_bind,
                 "n_rows_heat_cp_binding": int(heat_rows.size), "n_rows": ns}
    if heat_rows.size:
        last = int(heat_rows.max())
        heat_info.update(last_row_heat_binds=last, last_step_heat_binds=int(steps["step"][last]),
                         last_t_heat_binds=float(steps["t"][last]),
                         heat_binds_at_last_row=bool(last == ns - 1))
    lim_int = float(np.nansum(steps["n_interp_lim"])) if ns else 0.0
    lim_flx = float(np.nansum(steps["n_flux_lim"])) if ns else 0.0
    last = ok_rows[-1] if ok_rows else None
    last_lbl = (f"at last finite output t={last['t']!r}" + (" (== t_final)" if last and
                abs(last["t"] - meta["t_final"]) <= 1e-12 * max(1, meta["t_final"]) else
                f" (t_final={meta['t_final']!r})")) if last else "none"
    i05 = nearest([r["t"] for r in ok_rows], 0.5) if ok_rows else None

    def sph(r):
        return {k: r[k] for k in ("t", "sph_thermal_maxmin", "sph_shock_absgrad_maxmin", "sph_shock_neggrad_maxmin",
                                  "sph_shock_rhopeak_maxmin",
                                  "sph_pjump_maxmin")}

    def fronts_at(t):
        return [f for f in fronts if f["t"] == t]

    rel_cols = ("mass_rel", "momx_over_mass0", "momy_over_mass0", "momz_over_mass0", "E_total_rel")
    cons_max = {c: float(np.nanmax(np.abs(_col(ok_rows, c)))) if ok_rows else np.nan for c in rel_cols}
    first_dt_exp = EXPECTED_FIRST_DT.get(N)
    summary = {
        "lane": meta["lane"], "N": N, "commit": meta["commit"], "run_dir": run_dir,
        "status": meta["status"], "t_final": meta["t_final"], "n_steps_steps_csv": ns,
        "n_outputs": len(snaps), "n_outputs_finite": len(ok_rows), "output_times": times,
        "nonfinite_outputs": nonfinite,
        "h5_dir": h5_dir, "h5_dir_source": h5_src, "n_h5_indexed": len(h5_index),
        "segments": meta["segments"], "seam_budget_rows": seam_budget_rows(steps, meta),
        "physics": {k: ph[k] for k in ("gamma", "R", "cv", "cp", "mu", "kappa0", "CFL", "dx", "p0", "E_bg")},
        "cfl_source": cfl_src, "positivity_block_run_meta": meta["positivity"],
        "conventions": {
            "population": "all N^3 interior cells for every field max/min/sum unless stated",
            "primitives": "from conservative npy: v=m/rho, p=(gamma-1)(E-0.5 rho|v|^2), T=p/(rho R), "
                          "c=sqrt(gamma R T)",
            "lambda_ac_axissum": "max over cells of sum_i(|v_i|+c) / dx",
            "lambda_ac_3vmag": "3*max over cells of (|v|+c) / dx  (spec sec. 8.1 formula; primary ratio)",
            "lambda_diff": "12*max(alpha)/dx^2, alpha_cv=kappa0 T^3/(rho c_v), alpha_cp=kappa0 T^3/(rho c_p)",
            "dt_limits": "CFL*dx/max sum_i(|v_i|+c); CFL*(3/14)dx^2/max(mu/rho); CFL*0.1dx^2/max(alpha_cp|cv); "
                         "binding = argmin over (acoustic, viscous, heat_cp)",
            "dt_next_matching": "snapshot t_k matched to the steps.csv row s with |t_s-t_k|<=1e-12*max(1,t_k); "
                                "its dt_next and dtlim_* describe the state at t_k; t=0 uses run_meta dt0/limits_t0",
            "axis_line": "for even N the centre (0.5,0.5,0.5) is a cell corner: the axis line is the mean of the 2x2 "
                         "cell rows adjacent to it in the two transverse directions (index N/2-1 and N/2), sampled at "
                         "cell centres, r = |x_i - 0.5| (first sample r = dx/2); odd N: row N//2",
            "shock_radius_absgrad": "spec definition: radius of max |d rho/dr|. Axis line: np.gradient central "
                                    "differences at cell centres (resolution dx). Rays: forward differences of the "
                                    "dx/4 trilinear samples at segment midpoints, radius = mean midpoint of the tied "
                                    "run around the max (samples are piecewise linear between cell centres). May "
                                    "lock onto the steep INNER rise of the shell instead of the shock",
            "shock_radius_neggrad": "radius of max of -d rho/dr (density falling outward = the shock's outer edge); "
                                    "same discretisation as absgrad; added because |d rho/dr| is ambiguous",
            "shock_radius_rhopeak": "radius of max rho along the ray (rays only)",
            "pressure_jump_radius": "outermost radius where p >= 2*p0 = 1.2e-3, linear interpolation to p = 2*p0",
            "thermal_front_radius": "outermost radius where T >= 0.1, linear interpolation to T = 0.1",
            "front_flags": "'none' = level never reached on the ray (radius NaN); 'edge' = still above at ray end",
            "rays": "14 rays from the centre: +-x,+-y,+-z and the 8 body diagonals; step dx/4 from r=0 to "
                    "(0.5-dx/2)/max|u_i|; trilinear (scipy map_coordinates order 1 if available, else own)",
            "sphericity": "max/min over the 14 ray radii (NaN if any ray has no front)",
            "slices": "z=0.5 plane: even N mean of planes k=N/2-1 and N/2 (odd N: k=N//2); outputs nearest "
                      "t=0.1,0.5,1.0; cmap seismic, vmin/vmax = data range, raw units",
            "max_T_at_centre": "r(max T cell) <= sqrt(3) dx/2, i.e. one of the 8 cells touching the centre",
            "energies": "sum*dx^3; E_thermal=sum p/(gamma-1); E_kinetic=sum 0.5 rho|v|^2; E_total=sum E; "
                        "E_thermal_minus_bg subtracts p0/(gamma-1)*1 (unit box)",
            "conservation": "relative to the t=0 output: mass_rel, mom_i change / mass0, E_total_rel (incl. background "
                            "AND the injected P t -- see source.budget_per_output for the conservation statement)",
            "source_budget": "residual = E_total(t) - E_total_t0(run_meta, manager buffer) - P_discrete t; rel = /(P t)",
            "radial_profiles": "shell means over all cells, bins [j dx,(j+1)dx); complete_shell=1 iff r_hi<=0.5",
            "dtlim_plot": "dtlim_* of row i are next-step limits and are plotted at step i+1",
            "wall_per_step": "wall_steps.csv, mean over steps >= 10",
        },
        "first_dt": {"run_meta_dt0": meta["dt0"], "steps_row0_dt_used": float(steps["dt_used"][0]) if ns else np.nan,
                     "expected_sec6_heat_cp": first_dt_exp if first_dt_exp is not None else "n/a for this N",
                     "rel_dev_dt0_vs_expected": relerr(meta["dt0"], first_dt_exp) if first_dt_exp else np.nan,
                     "note": "sec. 6 value is rounded to 3 digits"},
        "lambda_ratio_cv_over_ac_3vmag": {
            "t0": ok_rows[0]["ratio_cv_over_ac_3vmag"] if ok_rows else np.nan,
            "last_output": {"t": last["t"], "value": last["ratio_cv_over_ac_3vmag"]} if last else None,
            "max_over_outputs": best("ratio_cv_over_ac_3vmag", max),
            "min_over_outputs": best("ratio_cv_over_ac_3vmag", min),
            "population": "per output: max over all cells of each rate (the two maxima may sit in different cells)"},
        "lambda_ratio_cv_over_ac_axissum_last": last["ratio_cv_over_ac_axissum"] if last else np.nan,
        "binding_transitions_steps_csv": trans,
        "heat_binding": heat_info,
        "max_mach_over_outputs": best("max_mach", max),
        "max_T_over_outputs": best("max_T", max),
        "max_T_over_steps_post_step_state": float(np.nanmax(steps["max_T"])) if ns else np.nan,
        "min_rho_over_outputs": best("min_rho", min),
        "min_rho_over_steps_post_step_state": float(np.nanmin(steps["min_rho"])) if ns else np.nan,
        "min_p_over_outputs": best("min_p", min),
        "min_p_over_rk_stages_all_steps": float(np.nanmin(steps["min_p_stages"])) if ns else np.nan,
        "min_rho_over_rk_stages_all_steps": float(np.nanmin(steps["min_rho_stages"])) if ns else np.nan,
        "last_output_label": last_lbl,
        "shock_radius_last_output": {"absgrad_axis_mean": last["shock_r_absgrad_axis_mean"],
                                     "neggrad_axis_mean": last["shock_r_neggrad_axis_mean"],
                                     "pjump_axis_mean": last["shock_r_pjump_axis_mean"]} if last else None,
        "thermal_front_radius_last_output_axis_mean": last["thermal_r_axis_mean"] if last else np.nan,
        "fronts_last_output": fronts_at(last["t"]) if last else [],
        "max_T_location_per_output": [{"t": r["t"], "r_max_T": r["r_max_T"], "at_centre": r["max_T_at_centre"],
                                       "min_rho": r["min_rho"], "r_min_rho": r["r_min_rho"],
                                       "max_alpha_cv": r["max_alpha_cv"], "r_alpha_cv_max": r["r_alpha_cv_max"]}
                                      for r in ok_rows],
        "conservation_max_abs_over_outputs": cons_max,
        "source": {"record_run_meta": src, "P_discrete_used": meta["P"], "P_numpy_recomputed": P_np_diag,
                   "E_total_t0_run_meta": meta["E_total_t0_meta"],
                   "budget_per_output": [{"t": r["t"], "E_total": r["E_total"], "E_injected_Pt": r["E_injected_Pt"],
                                          "residual_abs": r["E_budget_residual_abs"],
                                          "residual_rel_Pt": r["E_budget_residual_rel_Pt"],
                                          "E_thermal": r["E_thermal"], "E_kinetic": r["E_kinetic"],
                                          "E_kinetic_over_E_added": r["E_kinetic_over_E_added"]} for r in ok_rows],
                   "budget_max_abs_rel_over_outputs": float(np.nanmax(np.abs(_col(ok_rows, "E_budget_residual_rel_Pt"))))
                   if len(ok_rows) > 1 else np.nan,
                   "budget_per_step": step_budget,
                   "note": "E_total_rel (conservation block) is NOT a conservation error in Q10: it contains P t"},
        "shock_radius_fits": fits,
        "shock_radius_reference": "constant-power blast R = xi (P t^3/rho0)^(1/5): exponent 0.6",
        "xi_per_output": [{"t": r["t"], "xi_pjump": r["xi_pjump"], "xi_neggrad": r["xi_neggrad"],
                           "pjump_axis_flags_ok": r["_pjump_axis_flags_ok"]} for r in ok_rows if r["t"] > 0],
        "limiters": {"n_interp_lim_total": lim_int, "n_flux_lim_total": lim_flx,
                     "all_zero_throughout": bool(lim_int == 0 and lim_flx == 0),
                     "statement": ("limiter counts are ZERO at every step" if lim_int == 0 and lim_flx == 0
                                   else "limiters ACTIVE (see diagnostics.csv per interval)"),
                     "population": "all steps.csv rows, summed over the 3 RK stages"},
        "wall_step_s_mean_step_ge10": wall_mean, "wall_rows_step_ge10": len(wv_all),
        "timing_json": {k: timing.get(k) for k in ("t_f_ms_mean", "t_f_ms_std", "t_f_ms_min", "snapshot_t",
                                                   "wall_step_s_mean_step_ge10", "n_steps", "t_final", "status")},
        "sphericity_t0.5": sph(ok_rows[i05]) if i05 is not None else None,
        "sphericity_last_output": sph(last) if last else None,
        "iso_surfaces": iso_info,
        "slice_outputs": {f"{nt:.1f}": times[i] for nt, i in want_slice.items()},
        "profile_outputs": {f"{nt:.1f}": times[i] for nt, i in want_prof.items()},
        "consistency_checks": checks, "n_checks_failed": n_fail,
        "notes": notes,
    }
    null_fields = []
    js = to_json(summary, "summary", null_fields)
    js["null_fields"] = null_fields
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(js, fh, indent=2, allow_nan=False)
    print(f"diagnostics written to {out}; outputs={len(snaps)} finite={len(ok_rows)} "
          f"checks_failed={n_fail} null_fields={len(null_fields)}", flush=True)


if __name__ == "__main__":
    main()
