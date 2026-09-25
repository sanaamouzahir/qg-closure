"""P2 lane S: post-processing diagnostics of one run (P2_SPEC.md sec. 8).  Pure numpy/scipy/h5py/matplotlib
(+ scikit-image if present) -- NO jax import (safe on any node).

Usage (layout v2: cwd = <run>/code, --run-dir = the run root):
  python diagnostics.py --run-dir .. [--sedov] [--h5-dir DIR]      (layout v2: cwd = <run>/code, .. = run root)

Reads <run-dir>/setup/run_meta.json, tables/{step_history.csv, timing.json} (written by run_pilot.py) and the
JAX-Fluids h5 outputs in run_meta["h5_dir"] (or --h5-dir; else <run-dir>/output/*/domain if the run was
moved).  Writes <run-dir>/tables/ (csv/json) and PNGs directly to <run-dir>/plots/lane_diagnostics_png/:
diagnostics.csv (one row per unique output time), summary.json, PNGs; with --sedov also sedov.csv.

Conventions (stated once; every number in the outputs follows them):
- Population: the full periodic interior, N^3 cells (h5 files carry no halos; L001), unless a quantity
  says otherwise (axis lines, rays, shell bins -- defined where computed).
- h5 arrays are stored transposed -> .T on read, the run_pilot.read_h5_prim code path (L002).
- Constants: gamma, R, mu, kappa, CFL, the IC and the domain from the case / numerical JSONs (L011);
  c_v = R/(gamma-1), c_p = gamma c_v; dx = 1/N (checked against the stored grid if present).
  Ambient p0 = the case JSON's p lambda evaluated at the corner (0,0,0); spot p_s = at the centre;
  c_s = sqrt(gamma p_s / rho).  E_background = p0/(gamma-1) * domain volume.
- Centre x_c = (0.5,0.5,0.5); cell centres (i+0.5)/N; r = |x - x_c| (the centre is 0.5 away from every
  face, so the non-periodic distance is the physical one for r <= 0.5).
- Axis lines (item 3): N even -> the centre lies on cell faces; the line along axis a is the average of
  the 2x2 cells with transverse indices N/2-1 and N/2 (the line sits dx/2 off the axis in both transverse
  directions; its radius coordinate is the axial distance of the cell centre, (k+0.5) dx, k = 0..N/2-1).
- Shock / pressure-jump radius: np.gradient (central differences inside, one-sided at the ends) on the
  1-D profile, argmax of -d f/dr (the outward-DEcreasing flank = the shock; see peak_radius for why the
  spec's |d f/dr| is kept only as the secondary shock_r_absgrad_*), then refined by the vertex of the
  parabola through the argmax and its two neighbours (shock_r_*; raw argmax radius: shock_r_cell_*).
  Gradient identically ~0 (e.g. rho at t=0) -> NaN.
- dt_used rule: the h5 output at t_out is written by the step that ends at t_out (the step_history row
  with the largest t <= t_out(1+1e-12)); that row's dt_next was computed by JAX-Fluids from exactly the
  state written to the h5 and is the dt USED by the following step -> column dt_next_after_output.
  t = 0: run_meta dt0.  cumulative steps = that row's step number (0 at t=0).
- Limiter counts per output interval: sum over step rows with t in (t_prev_out, t_out].
- Slices z = 0.5: average of the cell planes k = N/2-1 and N/2.
- Floats in JSON: np.isfinite-checked; non-finite -> null, path listed in "null_fields" (L016).
  CSV: repr of the float ('inf' for an infinite dt limit when kappa = 0, 'nan' for undefined).
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
# Layout v2 (restructure 2026-09-25): this file lives in <run>/code/; RUN_ROOT = <run> holds setup/ (case +
# numerical JSONs, run_meta/conversion), tables/, snapshots/, output/ (JAX-Fluids h5), plots/, logs/.
RUN_ROOT = os.path.dirname(HERE)
E0_SPEC = 1.928e-3                 # P2_SPEC sec. 3 (sharp-sphere E0), the brief's reference value
E0_SUPERVISOR_CONTINUOUS = 1.9736e-3   # brief: supervisor's continuous tanh-profile energy (compared, not used)
T_FRONT = 0.1                      # thermal-front level (spec sec. 8.3)
RHO_ISO = 2.0                      # shock iso level (spec sec. 8.6)
SLICE_TIMES = (0.1, 0.5, 1.0)
SEDOV_TIMES = (0.5, 1.0)
FIT_WINDOW = (0.2, 1.2)
DPI = 150
FIELD_INTERPOLATION = "gaussian"                    # every field canvas (imshow); user order 2026-09-25
T_TOL = 1e-12

CSV_COLS = [
    "t", "status", "steps_cum", "dt_next_after_output", "dt_formula", "dt_rel_mismatch", "dt_clipped_to_end",
    "binding", "dt_acoustic", "dt_viscous", "dt_heat_cp", "dt_heat_cv",
    "lambda_diff_cv", "lambda_diff_cp", "lambda_ac", "ratio_diff_cv_over_ac", "ac_sum_max",
    "r_argmax_alpha_cv", "r_argmax_vmag_plus_c",
    "mach_max", "T_max", "T_min", "rho_min", "p_min", "vmag_max", "c_max", "eos_T_rel_err_max",
    "shock_r_mean", "shock_r_min", "shock_r_max", "shock_r_cell_mean", "shock_r_absgrad_mean",
    "pjump_r_mean", "pjump_r_min", "pjump_r_max",
    "tfront_r_mean", "tfront_r_min", "tfront_r_max",
    "shock_diag_r_mean", "tfront_diag_r_mean", "shock_sphericity", "tfront_sphericity",
    "axis_ray_vs_line_shock_max_abs",
    "E_thermal", "E_kinetic", "E_total", "E_blast",
    "mass", "momx", "momy", "momz", "mass_rel", "mom_rel_x", "mom_rel_y", "mom_rel_z", "energy_rel",
    "n_interp_interval", "n_flux_interval", "n_interp_cum", "n_flux_cum",
    "step_min_rho_interval", "step_min_p_interval", "n_steps_interval",
]
AXES = [("+x", 0, 1), ("-x", 0, -1), ("+y", 1, 1), ("-y", 1, -1), ("+z", 2, 1), ("-z", 2, -1)]
DIAGS = [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]


# ============================================================================ inputs
def _resolve(path, run_dir):
    """Absolute path from run_meta if it exists; else the same basename in <run>/setup (layout v2), the code
    folder, or next to the run dir (run moved)."""
    if os.path.exists(path):
        return path
    for cand in (os.path.join(run_dir, "setup", os.path.basename(path)), os.path.join(HERE, os.path.basename(path)),
                 os.path.join(os.path.dirname(os.path.abspath(run_dir)), os.path.basename(path))):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(path)


def load_meta(run_dir):
    meta = json.load(open(os.path.join(run_dir, "setup", "run_meta.json")))
    out = {k: meta[k] for k in ("N", "lane", "case_json", "numerical_json", "h5_dir", "dt0", "kappa0", "mu",
                                "commit", "status")}       # KeyError hard-fail (L011)
    out["N"] = int(out["N"])
    out["dt0"] = float(out["dt0"])
    out["case_json_used"] = _resolve(out["case_json"], run_dir)
    out["numerical_json_used"] = _resolve(out["numerical_json"], run_dir)
    return out


def load_physics(case_json, numerical_json, meta):
    case, num = json.load(open(case_json)), json.load(open(numerical_json))
    eos = case["material_properties"]["equation_of_state"]
    tr = case["material_properties"]["transport"]
    gamma, R = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    c_v = R / (gamma - 1.0)
    kap = tr["thermal_conductivity"]["value"]
    if isinstance(kap, (int, float)):
        k0 = float(kap)
        kappa_fn = (lambda T, k0=k0: np.full_like(T, k0))
        kappa_desc = f"constant {k0!r}"
    else:
        m = re.fullmatch(r"\s*lambda\s+T\s*:\s*([-+0-9.eE]+)\s*\*\s*T\s*\*\*\s*3\s*", kap)
        if m is None:
            raise ValueError(f"unsupported thermal_conductivity lambda: {kap!r}")
        k0 = float(m.group(1))
        f = eval(kap, {"jnp": np, "np": np})
        kappa_fn = (lambda T, f=f: np.asarray(f(T), dtype=np.float64))
        kappa_desc = kap
    mu = float(tr["dynamic_viscosity"]["value"])
    ic = case["initial_condition"]
    rho_ic = float(ic["rho"])
    p_fn = eval(ic["p"], {"jnp": np, "np": np})
    dom = case["domain"]
    ranges = [dom[a]["range"] for a in "xyz"]
    cells = [int(dom[a]["cells"]) for a in "xyz"]
    assert all(c == meta["N"] for c in cells), (cells, meta["N"])
    assert all(r == ranges[0] for r in ranges), "anisotropic / shifted domain not supported"
    L = float(ranges[0][1] - ranges[0][0])
    lo = float(ranges[0][0])
    p0 = float(p_fn(lo, lo, lo))
    xc = lo + 0.5 * L
    p_s = float(p_fn(xc, xc, xc))
    ph = {"gamma": gamma, "R": R, "c_v": c_v, "c_p": gamma * c_v, "mu": mu, "kappa0": k0,
          "kappa_desc": kappa_desc, "kappa_fn": kappa_fn,
          "CFL": float(num["conservatives"]["time_integration"]["CFL"]),
          "rho_ic": rho_ic, "p0_ambient": p0, "p_spot_centre": p_s, "c_s": math.sqrt(gamma * p_s / rho_ic),
          "L": L, "lo": lo, "volume": L ** 3, "t_end": float(case["general"]["end_time"]),
          "save_dt": float(case["general"]["save_dt"])}
    ph["E_background"] = p0 / (gamma - 1.0) * ph["volume"]
    # consistency with run_meta (L003): same mu and kappa0
    ph["check_mu_vs_run_meta"] = abs(mu - float(meta["mu"]))
    try:
        ph["check_kappa0_vs_run_meta"] = abs(k0 - float(meta["kappa0"]))
    except (TypeError, ValueError):
        ph["check_kappa0_vs_run_meta"] = f"run_meta kappa0 non-numeric: {meta['kappa0']!r}"
    return ph


def _f(s):
    s = (s or "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def load_step_history(run_dir):
    cols = ["step", "t", "dt_used", "dt_next", "n_interp", "n_flux", "min_rho", "min_p", "wall_step_s"]
    data = {c: [] for c in cols}
    with open(os.path.join(run_dir, "tables", "step_history.csv"), newline="") as fh:
        rd = csv.DictReader(fh)
        miss = [c for c in cols if c not in (rd.fieldnames or [])]
        if miss:
            raise KeyError(f"step_history.csv missing columns {miss}")
        for row in rd:
            for c in cols:
                data[c].append(_f(row[c]))
    h = {c: np.asarray(v, dtype=np.float64) for c, v in data.items()}
    o = np.argsort(h["t"], kind="stable")
    return {c: v[o] for c, v in h.items()}


def read_h5(path, N):
    """run_pilot.read_h5_prim code path (.T on every array) + temperature; grid checked if stored."""
    with h5py.File(path, "r") as f:
        d = {"t": float(f["time"][()]),
             "rho": np.asarray(f["primitives/density"][()], dtype=np.float64).T,
             "vel": np.asarray(f["primitives/velocity"][()], dtype=np.float64).T,
             "p": np.asarray(f["primitives/pressure"][()], dtype=np.float64).T,
             "T": np.asarray(f["primitives/temperature"][()], dtype=np.float64).T}
        grid = {a: np.asarray(f[f"domain/grid{a.upper()}"][()], dtype=np.float64).ravel()
                for a in "xyz" if f"domain/grid{a.upper()}" in f}
    for k in ("rho", "p", "T"):
        assert d[k].shape == (N, N, N), (k, d[k].shape, path)
    assert d["vel"].shape == (3, N, N, N), (d["vel"].shape, path)
    d["grid_max_abs_dev"] = (max(float(np.max(np.abs(g - (np.arange(N) + 0.5) / N))) for g in grid.values())
                             if grid else np.nan)
    return d


def list_h5(h5_dir):
    files = sorted(glob.glob(os.path.join(h5_dir, "data_*.h5")))
    if not files:
        raise FileNotFoundError(f"no data_*.h5 in {h5_dir}")
    items = []
    for f in files:
        with h5py.File(f, "r") as h:
            items.append((float(h["time"][()]), f))
    items.sort(key=lambda it: it[0])
    out, seen = [], set()
    for t, f in items:
        if round(t, 12) in seen:             # final forced output may duplicate the last time
            continue
        seen.add(round(t, 12))
        out.append((t, f))
    return out, len(files)


# ============================================================================ geometry helpers
def peak_radius(r, f, rmin=None, mode="neg"):
    """(parabola-refined r, cell r) of the steepest gradient along a 1-D profile; NaN if the gradient ~ 0.
    mode "neg": max of -df/dr (f DEcreasing outward = the shock flank: post-shock peak -> ambient);
    mode "abs": max |df/dr| (the spec's literal wording).  Why "neg" is the primary: behind a Sedov shock
    rho rises steeply toward the shock (rho/rho2 ~ 0.5 at r ~ 0.93 r_s for gamma=5/3, sedov_ref), so on a
    coarse grid the INNER flank can be steeper than the shock drop -- seen on the synthetic N=32 fixture
    (|grad| picked 0.263 where the drop sits at 0.33).  Both are reported."""
    grad = np.gradient(f, r)
    g = -grad if mode == "neg" else np.abs(grad)
    sel = np.ones_like(r, dtype=bool) if rmin is None else (r > rmin)
    if not np.any(sel):
        return np.nan, np.nan
    gs = np.where(sel, g, -np.inf)
    scale = max(float(np.max(np.abs(f))), 1e-300) / max(float(r[-1] - r[0]), 1e-300)
    i = int(np.argmax(gs))
    if not np.isfinite(gs[i]) or gs[i] <= 1e-10 * scale:
        return np.nan, np.nan
    rc = float(r[i])
    if 0 < i < len(r) - 1 and np.isfinite(gs[i - 1]) and np.isfinite(gs[i + 1]):
        y0, y1, y2 = gs[i - 1], gs[i], gs[i + 1]
        den = y0 - 2 * y1 + y2
        h = r[i + 1] - r[i]
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        return float(rc + np.clip(off, -0.5, 0.5) * h), rc
    return rc, rc


def outer_crossing(r, f, level):
    """Outermost radius where f >= level, linear interpolation to the next sample; NaN if never."""
    idx = np.nonzero(f >= level)[0]
    if idx.size == 0:
        return np.nan
    k = int(idx[-1])
    if k == len(r) - 1:
        return float(r[k])
    return float(r[k] + (f[k] - level) / (f[k] - f[k + 1]) * (r[k + 1] - r[k]))


def axis_line(field, a, sign, N):
    """2x2-averaged cell line along axis a from the centre, direction sign; returns (r, values)."""
    h = N // 2
    sub = field[(slice(None) if a == 0 else slice(h - 1, h + 1),
                 slice(None) if a == 1 else slice(h - 1, h + 1),
                 slice(None) if a == 2 else slice(h - 1, h + 1))]
    other = tuple(x for x in range(3) if x != a)
    line = sub.mean(axis=other)
    half = line[h:] if sign > 0 else line[:h][::-1]
    r = (np.arange(h) + 0.5) / N
    return r, half


def ray(field, direction, N, ds):
    """Trilinear samples (map_coordinates order=1) on a ray from the centre; index coord = x N - 0.5."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    smax = (0.5 - 0.5 / N) / np.max(np.abs(d))       # stays inside the cell-centre hull
    s = np.arange(0.0, smax + 1e-12, ds)
    pts = 0.5 + s[None, :] * d[:, None]
    coords = pts * N - 0.5
    return s, ndimage.map_coordinates(field, coords, order=1, mode="nearest")


# ============================================================================ per-output scalars
def step_row_at(t_out, hist):
    sel = np.nonzero(hist["t"] <= t_out * (1 + T_TOL) + T_TOL)[0]
    return int(sel[-1]) if sel.size else None


def output_row(d, ph, hist, meta, t_prev):
    N = meta["N"]
    dx = 1.0 / N
    rho, vel, p, T = d["rho"], d["vel"], d["p"], d["T"]
    gamma, CFL, mu = ph["gamma"], ph["CFL"], ph["mu"]
    row = {"t": d["t"], "status": "ok"}
    vmag = np.sqrt(np.sum(vel ** 2, axis=0))
    c = np.sqrt(gamma * p / rho)
    kap = ph["kappa_fn"](T)
    alpha_cv = kap / (rho * ph["c_v"])
    alpha_cp = kap / (rho * ph["c_p"])
    ctr = (np.arange(N) + 0.5) / N - 0.5
    X, Y, Z = np.meshgrid(ctr, ctr, ctr, indexing="ij")
    Rr = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)

    # 1. stiffness rates
    row["lambda_diff_cv"] = 12.0 * float(alpha_cv.max()) / dx ** 2
    row["lambda_diff_cp"] = 12.0 * float(alpha_cp.max()) / dx ** 2
    vpc = vmag + c
    row["lambda_ac"] = 3.0 * float(vpc.max()) / dx
    row["ratio_diff_cv_over_ac"] = row["lambda_diff_cv"] / row["lambda_ac"]
    ac_sum = np.sum(np.abs(vel), axis=0) + 3.0 * c        # the stepper's acoustic quantity
    row["ac_sum_max"] = float(ac_sum.max())
    row["r_argmax_alpha_cv"] = (float(Rr.flat[int(np.argmax(alpha_cv))]) if alpha_cv.max() > 0 else np.nan)
    row["r_argmax_vmag_plus_c"] = float(Rr.flat[int(np.argmax(vpc))])

    # 2. dt limits (same formulas as run_pilot.limits; the check vs dt_next below is the independent test)
    inf = float("inf")
    lim = {"acoustic": CFL * dx / row["ac_sum_max"],
           "viscous": CFL * (3.0 / 14.0) * dx ** 2 / float(np.max(mu / rho)),
           "heat_cp": inf if alpha_cp.max() == 0 else CFL * 0.1 * dx ** 2 / float(alpha_cp.max()),
           "heat_cv": inf if alpha_cv.max() == 0 else CFL * 0.1 * dx ** 2 / float(alpha_cv.max())}
    for k, v in lim.items():
        row[f"dt_{k}"] = v
    formula = {k: lim[k] for k in ("acoustic", "viscous", "heat_cp")}   # spec sec. 6 formula (c_p heat limit)
    row["binding"] = min(formula, key=formula.get)
    row["dt_formula"] = formula[row["binding"]]
    irow = step_row_at(d["t"], hist)
    if irow is None:
        row["steps_cum"], row["dt_next_after_output"] = 0, meta["dt0"]
    else:
        row["steps_cum"] = int(hist["step"][irow])
        row["dt_next_after_output"] = float(hist["dt_next"][irow])
        if abs(hist["t"][irow] - d["t"]) > 1e-9 * max(1.0, d["t"]):
            row["status"] = f"ok|no_step_at_output(step t={hist['t'][irow]!r})"
    row["dt_rel_mismatch"] = abs(row["dt_next_after_output"] - row["dt_formula"]) / row["dt_formula"]
    # the last step is clipped to land on t_end: a smaller dt_next there is expected, not a mismatch
    row["dt_clipped_to_end"] = bool(row["dt_next_after_output"] < row["dt_formula"] * (1 - 1e-10)
                                    and d["t"] + row["dt_formula"] > ph["t_end"] * (1 - 1e-12))

    # 3. flow
    row["mach_max"] = float(np.max(vmag / c))
    row["T_max"], row["T_min"] = float(T.max()), float(T.min())
    row["rho_min"], row["p_min"] = float(rho.min()), float(p.min())
    row["vmag_max"], row["c_max"] = float(vmag.max()), float(c.max())
    row["eos_T_rel_err_max"] = float(np.max(np.abs(T - p / (rho * ph["R"])) / np.abs(T)))
    shock, shock_c, shock_abs, pj, tf = [], [], [], [], []
    for _, a, sg in AXES:
        r, fr = axis_line(rho, a, sg, N)
        v1, v2 = peak_radius(r, fr)
        shock.append(v1); shock_c.append(v2)
        shock_abs.append(peak_radius(r, fr, mode="abs")[0])
        r, fp = axis_line(p, a, sg, N)
        pj.append(peak_radius(r, fp, rmin=2 * dx)[0])
        r, ft = axis_line(T, a, sg, N)
        tf.append(outer_crossing(r, ft, T_FRONT))
    for name, arr in (("shock_r", shock), ("pjump_r", pj), ("tfront_r", tf)):
        arr = np.asarray(arr)
        row[f"{name}_axes"] = arr.tolist()
        row[f"{name}_mean"] = float(np.mean(arr))
        row[f"{name}_min"] = float(np.min(arr))
        row[f"{name}_max"] = float(np.max(arr))
    row["shock_r_cell_mean"] = float(np.mean(shock_c))
    row["shock_r_absgrad_axes"] = shock_abs
    row["shock_r_absgrad_mean"] = float(np.mean(shock_abs))

    # 5. sphericity: axes (item 3 lines) + 8 half-diagonals (rays, step dx/4); axis rays as a cross-check
    ds = dx / 4.0
    sd, td = [], []
    for dvec in DIAGS:
        s, fr = ray(rho, dvec, N, ds)
        sd.append(peak_radius(s, fr)[0])
        s, ft = ray(T, dvec, N, ds)
        td.append(outer_crossing(s, ft, T_FRONT))
    row["shock_r_diag"], row["tfront_r_diag"] = sd, td
    row["shock_diag_r_mean"], row["tfront_diag_r_mean"] = float(np.mean(sd)), float(np.mean(td))
    ray_axis = []
    for _, a, sg in AXES:
        dvec = [0.0, 0.0, 0.0]
        dvec[a] = float(sg)
        s, fr = ray(rho, dvec, N, ds)
        ray_axis.append(peak_radius(s, fr)[0])
    row["axis_ray_vs_line_shock_max_abs"] = float(np.max(np.abs(np.asarray(ray_axis) - np.asarray(shock))))
    for name, allr in (("shock_sphericity", shock + sd), ("tfront_sphericity", tf + td)):
        allr = np.asarray(allr, dtype=np.float64)
        row[name] = float(allr.max() / allr.min()) if np.all(np.isfinite(allr)) and allr.min() > 0 else np.nan

    # energy / conservation
    vol = dx ** 3
    row["E_thermal"] = float(np.sum(p) / (gamma - 1.0) * vol)
    row["E_kinetic"] = float(np.sum(0.5 * rho * vmag ** 2) * vol)
    row["E_total"] = row["E_thermal"] + row["E_kinetic"]
    row["E_blast"] = row["E_total"] - ph["E_background"]
    row["mass"] = float(rho.sum() * vol)
    row["momx"], row["momy"], row["momz"] = (float((rho * vel[i]).sum() * vol) for i in range(3))

    # 4. limiter counts + step minima over (t_prev, t_out]
    if t_prev is None:
        m = np.zeros_like(hist["t"], dtype=bool)
    else:
        m = (hist["t"] > t_prev * (1 + T_TOL) + T_TOL) & (hist["t"] <= d["t"] * (1 + T_TOL) + T_TOL)
    row["n_steps_interval"] = int(np.count_nonzero(m))
    row["n_interp_interval"] = int(np.nansum(hist["n_interp"][m]))
    row["n_flux_interval"] = int(np.nansum(hist["n_flux"][m]))
    row["step_min_rho_interval"] = float(np.min(hist["min_rho"][m])) if np.any(m) else np.nan
    row["step_min_p_interval"] = float(np.min(hist["min_p"][m])) if np.any(m) else np.nan
    return row


def add_relatives(rows):
    ref = rows[0] if rows and rows[0]["status"].startswith("ok") else None
    ci = cf = 0
    for r in rows:
        ci += r.get("n_interp_interval", 0) if np.isfinite(r.get("n_interp_interval", np.nan)) else 0
        cf += r.get("n_flux_interval", 0) if np.isfinite(r.get("n_flux_interval", np.nan)) else 0
        r["n_interp_cum"], r["n_flux_cum"] = ci, cf
        if ref is None or not r["status"].startswith("ok"):
            for k in ("mass_rel", "mom_rel_x", "mom_rel_y", "mom_rel_z", "energy_rel"):
                r[k] = np.nan
            continue
        r["mass_rel"] = (r["mass"] - ref["mass"]) / ref["mass"]
        for a, k in zip("xyz", ("momx", "momy", "momz")):
            r[f"mom_rel_{a}"] = (r[k] - ref[k]) / (ref["mass"] * r["_c_s"])
        r["energy_rel"] = (r["E_total"] - ref["E_total"]) / ref["E_total"]


# ============================================================================ Sedov comparison
def shell_average(d, N, r_max):
    """Bins [k dx, (k+1) dx) of r = |x - x_c|; population: all cells with r < r_max.  Returns centres, means, counts."""
    dx = 1.0 / N
    ctr = (np.arange(N) + 0.5) / N - 0.5
    X, Y, Z = np.meshgrid(ctr, ctr, ctr, indexing="ij")
    R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    sel = R < r_max
    kb = np.floor(R[sel] / dx).astype(np.int64)
    nb = int(math.ceil(r_max / dx))
    cnt = np.bincount(kb, minlength=nb)[:nb]
    vmag = np.sqrt(np.sum(d["vel"] ** 2, axis=0))
    out = {"r": (np.arange(nb) + 0.5) * dx, "count": cnt}
    for name, f in (("rho", d["rho"]), ("p", d["p"]), ("vmag", vmag)):
        s = np.bincount(kb, weights=f[sel], minlength=nb)[:nb]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return out


def sedov_compare(d, N, ph, E0, shock_axes_mean, sedov_ref):
    dx = 1.0 / N
    t = d["t"]
    ref0 = sedov_ref.sedov_profile(np.array([0.5]), t, E0, rho0=ph["rho_ic"], gamma=ph["gamma"])
    r_s = ref0["r_shock"]
    sh = shell_average(d, N, 1.2 * r_s)
    ok = sh["count"] > 0
    rc = sh["r"]
    sed = sedov_ref.sedov_profile(rc, t, E0, rho0=ph["rho_ic"], gamma=ph["gamma"])
    rnum = peak_radius(rc[ok], sh["rho"][ok])[0] if np.count_nonzero(ok) >= 3 else np.nan
    popA = ok & (rc > 0) & (rc < 1.2 * r_s)
    popB = popA & (rc >= 2 * dx) & (np.abs(rc - r_s) >= 2 * dx)
    res = {"t": t, "E0": E0, "r_s_sedov": r_s, "xi0": ref0["xi0"], "alpha": ref0["alpha"],
           "source": ref0["source"], "cross_check_passed": ref0["cross_check_passed"],
           "shock_r_shell_profile": rnum, "shock_r_axes_mean": shock_axes_mean,
           "shock_r_rel_err_shell": (rnum - r_s) / r_s, "shock_r_rel_err_axes": (shock_axes_mean - r_s) / r_s,
           "n_bins": int(len(rc)), "n_empty_bins": int(np.count_nonzero(~ok)),
           "n_bins_popA": int(np.count_nonzero(popA)), "n_bins_popB": int(np.count_nonzero(popB))}
    for name, sk in (("rho", "rho"), ("p", "p"), ("vmag", "u")):
        for pn, pop in (("A", popA), ("B", popB)):
            num, ref = sh[name][pop], sed[sk][pop]
            den = float(np.sqrt(np.sum(ref ** 2)))
            res[f"rel_l2_{name}_{pn}"] = float(np.sqrt(np.sum((num - ref) ** 2)) / den) if den > 0 else np.nan
    prof = {"r": rc, "count": sh["count"], "rho": sh["rho"], "p": sh["p"], "vmag": sh["vmag"],
            "rho_sedov": sed["rho"], "p_sedov": sed["p"], "u_sedov": sed["u"]}
    return res, prof


# ============================================================================ plots
def plot_slice(field2d, L, lo, path, label):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(field2d.T, origin="lower", extent=[lo, lo + L, lo, lo + L], cmap="seismic",
                   interpolation=FIELD_INTERPOLATION, aspect="equal")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(label)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_iso(vol, level, N, path):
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
    for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setlim(0, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return int(len(faces))


def _col(rows, k):
    return np.array([r.get(k, np.nan) for r in rows], dtype=np.float64)


def plot_timeseries(out, rows, hist, sedov_curves):
    t = _col(rows, "t")
    # dt history
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ok = np.isfinite(hist["t"]) & np.isfinite(hist["dt_used"])
    ax.plot(hist["t"][ok], hist["dt_used"][ok], lw=1, label="dt_used (step_history)")
    ax.plot(t, _col(rows, "dt_acoustic"), "o", ms=3, label="acoustic limit")
    ax.plot(t, _col(rows, "dt_viscous"), "s", ms=3, label="viscous limit")
    for k in ("dt_heat_cp", "dt_heat_cv"):
        v = _col(rows, k)
        if np.any(np.isfinite(v)):
            ax.plot(t, v, "^", ms=3, label=k[3:] + " limit")
    ax.set_yscale("log")
    ax.set_xlabel("t")
    ax.set_ylabel("dt")
    ax.legend()
    fig.savefig(os.path.join(out, "ts_dt.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    # extrema
    fig, axs = plt.subplots(3, 1, figsize=(6.4, 7.0), sharex=True)
    for ax, k, lab in zip(axs, ("rho_min", "T_max", "c_max"), ("min rho", "max T", "max c")):
        ax.plot(t, _col(rows, k), marker=".")
        ax.set_ylabel(lab)
    axs[-1].set_xlabel("t")
    fig.savefig(os.path.join(out, "ts_extrema.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    # shock radius
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(t, _col(rows, "shock_r_mean"), "o-", ms=3, label="6-axis mean")
    ax.fill_between(t, _col(rows, "shock_r_min"), _col(rows, "shock_r_max"), alpha=0.25, label="6-axis min-max")
    tt = np.linspace(max(1e-3, float(np.nanmin(t[t > 0])) if np.any(t > 0) else 1e-3), float(np.nanmax(t)), 200)
    for lab, pref in sedov_curves:
        ax.plot(tt, pref * tt ** 0.4, "--", label=lab)
    ax.set_xlabel("t")
    ax.set_ylabel("shock radius")
    ax.legend()
    fig.savefig(os.path.join(out, "ts_shock_radius.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    # energy
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k in ("E_thermal", "E_kinetic", "E_total", "E_blast"):
        ax.plot(t, _col(rows, k), marker=".", label=k)
    ax.set_xlabel("t")
    ax.set_ylabel("energy")
    ax.legend()
    fig.savefig(os.path.join(out, "ts_energy.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    # limiter counts
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k in ("n_interp_interval", "n_flux_interval", "n_interp_cum", "n_flux_cum"):
        ax.plot(t, _col(rows, k), marker=".", label=k)
    ax.set_xlabel("t")
    ax.set_ylabel("limiter activations")
    ax.legend()
    fig.savefig(os.path.join(out, "ts_limiter.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_sedov_profiles(path, profs):
    """profs: list of (E0 label, prof dict) at one time."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    p0 = profs[0][1]
    for ax, k, ks, lab in zip(axs, ("rho", "p", "vmag"), ("rho_sedov", "p_sedov", "u_sedov"),
                              ("rho", "p", "|v|")):
        ax.plot(p0["r"], p0[k], "o", ms=3, label="numerical (shell mean)")
        for elab, pr in profs:
            ax.plot(pr["r"], pr[ks], "-", label=f"Sedov {elab}")
        ax.set_xlabel("r")
        ax.set_ylabel(lab)
    axs[0].legend()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ============================================================================ output helpers
def _csv_val(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return v


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: _csv_val(r.get(c, "")) for c in cols})


def to_json(v, name, null_fields):
    if isinstance(v, dict):
        return {str(k): to_json(x, f"{name}.{k}", null_fields) for k, x in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [to_json(x, f"{name}[{i}]", null_fields) for i, x in enumerate(list(v))]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        if np.isfinite(v):
            return float(v)
        null_fields.append(name)
        return None
    if callable(v):
        return None
    return v


def nearest(times, target):
    return int(np.argmin(np.abs(np.asarray(times) - target)))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--sedov", action="store_true")
    ap.add_argument("--h5-dir", default=None, help="override run_meta h5_dir (run moved)")
    ap.add_argument("--out-root", default=None,
                    help="write tables/ and plots/lane_diagnostics_png/ under this dir instead of <run-dir> "
                         "(re-checks of an archived run; inputs stay read-only). Default: <run-dir>")
    a = ap.parse_args()
    run_dir = a.run_dir if os.path.isabs(a.run_dir) else os.path.normpath(os.path.join(os.getcwd(), a.run_dir))
    out_root = run_dir if a.out_root is None else (
        a.out_root if os.path.isabs(a.out_root) else os.path.normpath(os.path.join(os.getcwd(), a.out_root)))
    out = os.path.join(out_root, "tables")                                # csv/json (layout v2)
    png_out = os.path.join(out_root, "plots", "lane_diagnostics_png")     # PNG-only folder
    os.makedirs(out, exist_ok=True)
    os.makedirs(png_out, exist_ok=True)

    meta = load_meta(run_dir)
    N = meta["N"]
    assert N % 2 == 0, "axis-line convention assumes N even"
    ph = load_physics(meta["case_json_used"], meta["numerical_json_used"], meta)
    assert abs(ph["L"] - 1.0) < 1e-15 and abs(ph["lo"]) < 1e-15, "dx = 1/N and x_c = 0.5 assume the unit cube"
    hist = load_step_history(run_dir)
    h5_dir = a.h5_dir or meta["h5_dir"]
    if not a.h5_dir and not os.path.isdir(h5_dir):      # layout v2: run_meta holds the pre-move absolute path
        cands = sorted(glob.glob(os.path.join(run_dir, "output", "*", "domain")))
        h5_dir = cands[0] if cands else h5_dir
    files, n_raw = list_h5(h5_dir)
    times = [t for t, _ in files]
    timing_path = os.path.join(run_dir, "tables", "timing.json")
    timing = json.load(open(timing_path)) if os.path.exists(timing_path) else None

    keep_times = {nearest(times, nt) for nt in SLICE_TIMES + SEDOV_TIMES}
    rows, kept, grid_dev = [], {}, []
    t_prev = None
    for i, (_, path) in enumerate(files):
        d = read_h5(path, N)
        grid_dev.append(d["grid_max_abs_dev"])
        if not all(np.all(np.isfinite(d[k])) for k in ("rho", "vel", "p", "T")):
            rows.append({"t": d["t"], "status": "nonfinite"})
            print(f"t={d['t']:.6f} NONFINITE fields -- row skipped", flush=True)
            t_prev = d["t"]
            continue
        row = output_row(d, ph, hist, meta, t_prev)
        row["_c_s"] = ph["c_s"]
        rows.append(row)
        if i in keep_times:
            kept[i] = d
        t_prev = d["t"]
        print(f"t={d['t']:.6f} steps={row['steps_cum']} binding={row['binding']} dt_mismatch="
              f"{row['dt_rel_mismatch']:.2e} shock_r={row['shock_r_mean']:.4f} rho_min={row['rho_min']:.3e}",
              flush=True)
    add_relatives(rows)
    write_csv(os.path.join(out, "diagnostics.csv"), rows, CSV_COLS)
    ok_rows = [r for r in rows if r["status"].startswith("ok")]

    # ---- slices + iso ----
    notes, slices = [], {}
    h = N // 2
    for nt in SLICE_TIMES:
        i = nearest(times, nt)
        slices[f"{nt:.1f}"] = times[i]
        if i not in kept:
            notes.append(f"slices at nominal t={nt:.1f} skipped: fields non-finite")
            continue
        d = kept[i]
        vmag = np.sqrt(np.sum(d["vel"] ** 2, axis=0))
        for fname, f, lab in (("T", d["T"], "T"), ("rho", d["rho"], "rho"), ("p", d["p"], "p"),
                              ("vmag", vmag, "|v|")):
            sl = 0.5 * (f[:, :, h - 1] + f[:, :, h])
            plot_slice(sl, ph["L"], ph["lo"], os.path.join(png_out, f"slice_{fname}_t{nt:.1f}.png"), lab)
    i_iso = nearest(times, 0.5)
    iso = {"t": times[i_iso]}
    try:
        import skimage  # noqa: F401
        have_sk = True
    except ImportError:
        have_sk = False
        iso["status"] = "iso: skimage missing"
    if have_sk and i_iso in kept:
        d = kept[i_iso]
        for key, vol, lev, fn in (("shock_rho2", d["rho"], RHO_ISO, "iso_rho2_t0.5.png"),
                                  ("thermal_T0.1", d["T"], T_FRONT, "iso_T0.1_t0.5.png")):
            if vol.min() < lev < vol.max():
                iso[key] = {"level": lev, "n_faces": plot_iso(vol, lev, N, os.path.join(png_out, fn)), "png": fn}
            else:
                iso[key] = {"level": lev, "skipped_reason": f"level outside [{vol.min()!r}, {vol.max()!r}]"}
    elif have_sk:
        iso["status"] = "fields non-finite at t~0.5"

    # ---- Sedov curves for the radius plot ----
    import importlib
    E0_disc = ok_rows[0]["E_blast"] if ok_rows and abs(ok_rows[0]["t"]) < 1e-14 else np.nan
    sedov_mod, sedov_val = None, None
    try:
        sys.path.insert(0, HERE)
        sedov_mod = importlib.import_module("sedov_ref")
    except ImportError as e:
        notes.append(f"sedov_ref import failed: {e}")
    curves = []
    if sedov_mod is not None:
        xi0 = sedov_mod.own_profile(np.array([0.1]), 1.0, 1.0, ph["rho_ic"], ph["gamma"])["xi0"]
        curves.append((f"Sedov E0={E0_SPEC:g}", xi0 * (E0_SPEC / ph["rho_ic"]) ** 0.2))
        if np.isfinite(E0_disc) and E0_disc > 0:
            curves.append((f"Sedov E0={E0_disc:.5g} (discrete t=0)", xi0 * (E0_disc / ph["rho_ic"]) ** 0.2))
    else:
        curves.append(("0.330 t^0.4 (spec)", 0.330))
    plot_timeseries(png_out, ok_rows, hist, curves)

    # ---- Sedov profiles ----
    sedov_out = None
    if a.sedov:
        if sedov_mod is None:
            raise ImportError("--sedov requested but sedov_ref could not be imported")
        sedov_val = sedov_mod.validate()
        sedov_out = {"populations": {
            "A": "all non-empty shell bins with 0 < r_bin_centre < 1.2 r_s(Sedov, that E0)",
            "B": "A minus the core r_bin_centre < 2 dx and minus the shock band |r_bin_centre - r_s| < 2 dx"},
            "binning": ("bins [k dx, (k+1) dx) of r = |x - x_c|, value = unweighted mean over the cells in the bin, "
                        "bin radius = (k+0.5) dx; cells with r < 1.2 r_s(Sedov, that E0); rel-l2 unweighted over bins"),
            "ambient_note": ("Sedov ambient rho0 = case IC rho, p0 = 0 (strong-shock limit); the real ambient "
                             f"p0 = {ph['p0_ambient']!r} (enters population A outside the shock)"),
            "E0_spec": E0_SPEC, "E0_discrete_t0": E0_disc,
            "E0_supervisor_continuous": E0_SUPERVISOR_CONTINUOUS,
            "E0_discrete_over_supervisor_continuous": E0_disc / E0_SUPERVISOR_CONTINUOUS,
            "E0_discrete_over_spec": E0_disc / E0_SPEC,
            "results": []}
        csv_rows = []
        for nt in SEDOV_TIMES:
            i = nearest(times, nt)
            if i not in kept:
                notes.append(f"Sedov comparison at t~{nt} skipped: fields non-finite")
                continue
            d = kept[i]
            srow = next(r for r in rows if r["t"] == d["t"])
            profs = []
            for lab, E0 in (("E0_spec", E0_SPEC), ("E0_discrete", E0_disc)):
                if not (np.isfinite(E0) and E0 > 0):
                    notes.append(f"Sedov {lab} skipped: E0={E0!r}")
                    continue
                res, prof = sedov_compare(d, N, ph, E0, srow["shock_r_mean"], sedov_mod)
                res["E0_label"], res["nominal_t"] = lab, nt
                sedov_out["results"].append(res)
                profs.append((f"{lab} ({E0:.5g})", prof))
                for k in range(len(prof["r"])):
                    csv_rows.append({"t": d["t"], "E0_label": lab, "E0": E0, "r": prof["r"][k],
                                     "count": int(prof["count"][k]), "rho": prof["rho"][k], "p": prof["p"][k],
                                     "vmag": prof["vmag"][k], "rho_sedov": prof["rho_sedov"][k],
                                     "p_sedov": prof["p_sedov"][k], "u_sedov": prof["u_sedov"][k]})
            if profs:
                plot_sedov_profiles(os.path.join(png_out, f"sedov_profiles_t{nt:.1f}.png"), profs)
        write_csv(os.path.join(out, "sedov.csv"), csv_rows,
                  ["t", "E0_label", "E0", "r", "count", "rho", "p", "vmag", "rho_sedov", "p_sedov", "u_sedov"])

    # ---- summary ----
    dts = hist["dt_used"][np.isfinite(hist["dt_used"])]
    wall = hist["wall_step_s"]
    late = np.isfinite(wall) & (hist["step"] >= 10)
    mism = [r["dt_rel_mismatch"] for r in ok_rows]
    mism_nc = [r["dt_rel_mismatch"] for r in ok_rows if not r["dt_clipped_to_end"]]
    fit = {"window": list(FIT_WINDOW), "radius": "shock_r_mean (6-axis, max -drho/dr, parabola-refined)"}
    tt, rr = _col(ok_rows, "t"), _col(ok_rows, "shock_r_mean")
    sel = (tt >= FIT_WINDOW[0] - 1e-9) & (tt <= FIT_WINDOW[1] + 1e-9) & np.isfinite(rr) & (rr > 0)
    fit["n_points"] = int(np.count_nonzero(sel))
    if fit["n_points"] >= 2:
        b, lna = np.polyfit(np.log(tt[sel]), np.log(rr[sel]), 1)
        fit["exponent"], fit["prefactor"] = float(b), float(math.exp(lna))
    else:
        fit["exponent"] = fit["prefactor"] = np.nan

    def at(nt, keys):
        i = nearest([r["t"] for r in ok_rows], nt) if ok_rows else None
        return {"t": ok_rows[i]["t"], **{k: ok_rows[i][k] for k in keys}} if i is not None else {}

    ni_tot = int(np.nansum(hist["n_interp"]))
    nf_tot = int(np.nansum(hist["n_flux"]))
    rel_keys = ("mass_rel", "mom_rel_x", "mom_rel_y", "mom_rel_z", "energy_rel")
    summary = {
        "lane": meta["lane"], "N": N, "run_status": meta["status"], "commit": meta["commit"],
        "h5_dir": h5_dir, "case_json_used": meta["case_json_used"],
        "numerical_json_used": meta["numerical_json_used"],
        "population": "full periodic interior, N^3 cells (see module docstring for lines/rays/bins)",
        "physics_from_json": {k: v for k, v in ph.items() if k != "kappa_fn"},
        "momentum_normalisation": "mom_rel_i = (mom_i - mom_i(t0)) / (mass(t0) * c_s), c_s = sqrt(gamma p_s/rho)",
        "energy_definition": "E_total = sum(p/(gamma-1) + 0.5 rho |v|^2) dx^3 (incl. background); "
                             "E_blast = E_total - p0/(gamma-1) * volume",
        "dt_rule": ("dt_next_after_output = step_history dt_next of the step ending at the output time "
                    "(computed from the written state; used by the next step); t=0: run_meta dt0; "
                    "dt_formula = min(acoustic, viscous, heat_cp) from the h5 fields"),
        "n_h5_files": n_raw, "n_unique_outputs": len(files), "output_times": times,
        "grid_check_max_abs_dev_from_cell_centres": float(np.nanmax(grid_dev)) if np.any(np.isfinite(grid_dev))
        else np.nan,
        "n_steps": int(len(hist["step"])),
        "t_final_last_step": float(hist["t"][-1]) if len(hist["t"]) else np.nan,
        "t_final_last_output": times[-1],
        "dt_first": float(hist["dt_used"][0]) if len(hist["t"]) else np.nan,
        "dt_min": float(dts.min()) if dts.size else np.nan, "dt_max": float(dts.max()) if dts.size else np.nan,
        "dt0_run_meta": meta["dt0"],
        "dt_formula_vs_dt_next_max_rel_mismatch_all": float(np.max(mism)) if mism else np.nan,
        "dt_formula_vs_dt_next_max_rel_mismatch_excl_clipped_to_end": float(np.max(mism_nc)) if mism_nc else np.nan,
        "binding_per_output": [(r["t"], r["binding"]) for r in ok_rows],
        "wall_step_s_mean_step_ge10": float(np.mean(wall[late])) if np.any(late) else np.nan,
        "wall_step_s_n_rows_step_ge10": int(np.count_nonzero(late)),
        "timing_json": ({k: timing.get(k) for k in ("t_f_ms_mean", "t_f_ms_std", "t_f_ms_min", "snapshot_t",
                                                    "wall_step_s_mean_step_ge10")} if timing else
                        "timing.json missing"),
        "max_mach_overall": float(np.max(_col(ok_rows, "mach_max"))),
        "max_T_overall": float(np.max(_col(ok_rows, "T_max"))),
        "min_rho_overall": float(np.min(_col(ok_rows, "rho_min"))),
        "min_p_overall": float(np.min(_col(ok_rows, "p_min"))),
        "max_lambda_ratio_diff_cv_over_ac": float(np.max(_col(ok_rows, "ratio_diff_cv_over_ac"))),
        "conservation_max_abs": {k: float(np.nanmax(np.abs(_col(ok_rows, k)))) for k in rel_keys},
        "limiter_totals": {"n_interp": ni_tot, "n_flux": nf_tot,
                           "interp_zero_throughout": ni_tot == 0, "flux_zero_throughout": nf_tot == 0,
                           "step_min_rho_overall": float(np.nanmin(hist["min_rho"])) if len(hist["t"]) else np.nan,
                           "step_min_p_overall": float(np.nanmin(hist["min_p"])) if len(hist["t"]) else np.nan},
        "sphericity_t0.5": at(0.5, ("shock_sphericity", "tfront_sphericity", "shock_r_axes", "shock_r_diag",
                                    "tfront_r_axes", "tfront_r_diag")),
        "sphericity_t1.0": at(1.0, ("shock_sphericity", "tfront_sphericity", "shock_r_axes", "shock_r_diag",
                                    "tfront_r_axes", "tfront_r_diag")),
        "axis_ray_vs_line_shock_max_abs_overall": float(np.nanmax(_col(ok_rows, "axis_ray_vs_line_shock_max_abs"))),
        "eos_T_rel_err_max_overall": float(np.nanmax(_col(ok_rows, "eos_T_rel_err_max"))),
        "shock_radius_fit": fit,
        "sedov_curve_prefactors": {lab: pref for lab, pref in curves},
        "E0_discrete_t0": E0_disc,
        "slice_times": slices, "slice_plane": "z=0.5: mean of cell planes k=N/2-1 and N/2",
        "iso": iso, "sedov": sedov_out, "sedov_ref_validation": sedov_val,
        "rows": rows, "notes": notes,
    }
    null_fields = []
    js = to_json(summary, "summary", null_fields)
    js["null_fields"] = null_fields
    with open(os.path.join(out, "summary.json"), "w", newline="\n") as fh:
        json.dump(js, fh, indent=1, allow_nan=False)
    print(f"diagnostics -> {out}; outputs={len(rows)} ok={len(ok_rows)} null_fields={len(null_fields)} "
          f"dt_mismatch_max(excl clipped)={summary['dt_formula_vs_dt_next_max_rel_mismatch_excl_clipped_to_end']}")


if __name__ == "__main__":
    main()
