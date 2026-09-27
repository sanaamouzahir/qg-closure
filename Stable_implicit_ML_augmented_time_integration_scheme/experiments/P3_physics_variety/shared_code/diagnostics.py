"""P3 physics-variety: post-processing diagnostics of one run (P3_DESIGN.md sec. 2 and 4).

Generalises the P2 lane-K1 diagnostics.py (same generic columns and names, same consistency checks); radial /
sphericity columns dropped; geometry columns per case family added (periodic_3d | planar_x | shear_y).
Pure numpy / h5py / matplotlib (Agg); scipy is not needed.  NO jax import.

Usage (cwd = <run>/code; --run-dir relative to this script's folder, or absolute; .. = run root):
  python diagnostics.py --run-dir ..

Reads  <run-dir>/setup/run_meta.json, tables/{steps.csv, wall_steps.csv, timing.json}, snapshots/cons_t*.npy (+ .json)
and the JAX-Fluids h5 outputs (run_meta["h5_dir"] if it exists, else <run-dir>/output/*/domain).
Writes <run-dir>/tables/: diagnostics.csv (one row per output time), profiles_t<t>.csv (4 times), summary.json;
PNGs to <run-dir>/plots/lane_diagnostics_png/ (PNG only; imshow interpolation='gaussian').

Contract / conventions (all repeated in summary.json["conventions"]):
- Field source: the conservative .npy snapshots (5,N,N,N) float64, interior only.  Primitives:
  v = m/rho, p = (gamma-1)(E - 0.5 rho |v|^2), T = p/(rho R), c = sqrt(gamma R T).
- Population for every field max/min/sum: ALL N^3 interior cells (periodic box [0,1]^3, cell centres (i+0.5)/N)
  unless a quantity says otherwise (plane averages, centre-8 cells, profile lines).
- Independent cross-checks (L008): (i) h5 temperature (JAX-Fluids' own EOS buffer) vs our T at every output;
  (ii) field-derived dt limits vs the step recorder's on-device limits and vs JAX-Fluids' own dt (dt_next);
  (iii) the t = 0 snapshot vs p3_cases.ic_numpy (independent numpy IC) at the cell centres;
  (iv) run_meta dt0 vs the dt formula on the numpy IC (run_pilot's first_dt_check, recomputed here).
- Non-finite (or non-positive rho/p) fields at an output: row status "nonfinite"/"nonpositive", scalars NaN, output
  skipped, script continues (L018).  Every float in summary.json passes np.isfinite; others are written as null and
  listed in "null_fields" (L016: null, never 0).
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kappa_law import parse_kappa, kappa_of  # noqa: E402  (single source of kappa(T), L009; pure python)
import p3_cases  # noqa: E402  (single source of the IC / geometry constants, L009)
DPI = 150
FIELD_INTERPOLATION = "gaussian"                    # every field canvas (imshow); user order 2026-09-25
TOL_DT = 1.0e-9                                     # consistency-flag threshold (relative)
TOL_T_H5 = 1.0e-10                                  # h5 temperature vs p/(rho R), relative
TOL_TIME_MATCH = 1.0e-12                            # snapshot t vs steps.csv t, relative to max(1,t)
TOL_IC = 1.0e-12                                    # t=0 snapshot vs numpy IC (relative to field max)
EPS = np.finfo(np.float64).eps

GENERIC_COLS = [
    "t", "status", "step_row", "cum_steps",
    # 1. stiffness
    "max_alpha_cv", "max_alpha_cp", "lambda_diff_cv", "lambda_diff_cp",
    "lambda_ac_axissum", "lambda_ac_3vmag", "ratio_cv_over_ac_3vmag", "ratio_cp_over_ac_3vmag",
    "ratio_cv_over_ac_axissum", "ratio_cp_over_ac_axissum",
    "x_alpha_cv_max", "y_alpha_cv_max", "z_alpha_cv_max", "rho_at_alpha_cv_max", "T_at_alpha_cv_max",
    # 2. dt limits + consistency
    "dt_acoustic", "dt_viscous", "dt_heat_cp", "dt_heat_cv", "dt_field_min", "binding_field",
    "dt_next_steps", "dt_used_next_row", "binding_next_steps", "dtmin_recorder",
    "relerr_field_vs_recorder", "relerr_field_vs_dt_next", "relerr_dt_next_vs_dt_used_next",
    "floor_dt_used_cancellation",
    "n_interp_lim_interval", "n_flux_lim_interval", "n_interp_lim_cum", "n_flux_lim_cum",
    "min_rho_stages_interval", "min_p_stages_interval", "n_steps_interval",
    "wall_step_mean_interval_step_ge10", "n_wall_interval_step_ge10",
    # 3. flow
    "max_mach", "max_vmag", "max_T", "min_T", "min_rho", "max_rho", "min_p", "max_p", "max_c",
    "E_thermal", "E_kinetic", "E_total", "identity_relerr_Eth_plus_Ek_vs_Etot",
    # 4. conservation
    "mass", "momx", "momy", "momz", "mass_rel", "momx_over_mass0", "momy_over_mass0", "momz_over_mass0",
    "E_total_rel",
    # common geometry-free
    "enstrophy", "E_kin_over_E_kin0",
]
H5_COLS = ["h5_found", "h5_has_T", "h5_max_abs_dT", "h5_max_rel_dT", "h5_max_abs_drho", "h5_max_abs_dp",
           "h5_max_abs_dv"]
GEOM_COLS = {
    "periodic_3d": ["c8_T", "c8_rho", "T_rms", "T_contrast"],
    "planar_x": ["x_T", "x_T_right", "x_T_left", "x_s", "x_s_right", "x_s_left", "x_s_grad", "planarity"],
    "shear_y": ["theta", "theta_T", "v_rms", "T_contrast_y"],
    "shock_blobs": ["x_s", "V_hot", "T_max_blob"],
    "shock_clouds": ["x_s", "V_cold", "M_cold", "T_min_cloud"],
}
# BLOBS is geometry "planar_x" in run.json (P3_DESIGN sec. 5) but carries the shock-blob columns of sec. 4.
PROFILE_COLS = {"planar_x": ["x", "rho_mean_yz", "p_mean_yz", "T_mean_yz", "u_mean_yz"],
                "shear_y": ["y", "rho_mean_xz", "T_mean_xz", "u_mean_xz", "v_rms_xz"],
                "periodic_3d": ["x", "T_line", "rho_line", "vmag_line"]}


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
    m["lane"] = str(meta["lane"])
    m["family"], m["try"] = p3_cases.by_lane(m["lane"])
    if meta.get("case") != p3_cases.case_name(m["family"], m["try"]):
        raise ValueError(f"run_meta case {meta.get('case')!r} != p3_cases name for lane {m['lane']}")
    m["kappa_str"] = str(meta["kappa"])
    k0, m["kappa_exp"] = parse_kappa(m["kappa_str"])
    assert k0 == m["kappa0"], (k0, m["kappa0"])
    m["h5_dir_meta"] = meta.get("h5_dir")
    m["h5_dirs_meta"] = meta.get("h5_dirs")
    m["segments"] = meta.get("segments", [])
    m["first_dt_check"] = meta.get("first_dt_check")
    return m


def load_cfl():
    p = os.path.join(RUN_ROOT, "setup", "numerical_setup.json")
    return float(load_json(p)["conservatives"]["time_integration"]["CFL"]), p     # no fallback (L010)


def load_steps(run_dir):
    num = ["step", "t", "dt_used", "dt_next", "n_interp_lim", "n_flux_lim", "min_rho_stages", "min_p_stages",
           "max_T", "min_rho", "max_alpha_cv", "max_alpha_cp", "max_sum_uc", "max_nu",
           "dtlim_acoustic", "dtlim_viscous", "dtlim_heat_cp", "dtlim_heat_cv"]
    cols = {c: [] for c in num}
    binding = []
    with open(os.path.join(run_dir, "tables", "steps.csv"), newline="") as fh:
        rd = csv.DictReader(fh)
        miss = [c for c in num + ["binding_next"] if c not in (rd.fieldnames or [])]
        if miss:
            raise KeyError(f"steps.csv missing columns {miss}")
        for row in rd:
            for c in num:                                # explicit numeric list, verified against the header above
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
    """list of JAX-Fluids domain folders in segment order.  Restart-chained runs (run_chain.py, Q10_128 pattern) write
    one case folder per segment (name, name-1, ...); every folder is indexed, the first file kept on equal times
    (the forced output at a restart is bitwise equal to the restart h5).  Single-segment runs: one folder, as before."""
    ds = [d for d in (meta.get("h5_dirs_meta") or []) if d and os.path.isdir(d)]
    if ds:
        return ds, "run_meta.h5_dirs (all segments)"
    d = meta["h5_dir_meta"]
    if d and os.path.isdir(d):
        return [d], "run_meta.h5_dir"
    cands = sorted(glob.glob(os.path.join(run_dir, "output", "*", "domain")), key=lambda q: (len(q), q))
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


# ============================================================================= geometry helpers
def cell_centres(N):
    return (np.arange(N, dtype=np.float64) + 0.5) / N


def ddx_periodic(f, axis, dx):
    """2nd-order central difference with periodic wrap."""
    return (np.roll(f, -1, axis=axis) - np.roll(f, 1, axis=axis)) / (2.0 * dx)


def enstrophy_of(v, dx):
    u, vv, w = v
    ox = ddx_periodic(w, 1, dx) - ddx_periodic(vv, 2, dx)
    oy = ddx_periodic(u, 2, dx) - ddx_periodic(w, 0, dx)
    oz = ddx_periodic(vv, 0, dx) - ddx_periodic(u, 1, dx)
    return float(np.sum(ox ** 2 + oy ** 2 + oz ** 2) * dx ** 3)


def outer_crossing(d, f, level):
    """Outermost distance where f >= level, linearly interpolated to f == level.
    (distance, flag): flag 'ok' | 'none' (never reaches level) | 'edge' (still >= level at the last cell)."""
    above = np.nonzero(f >= level)[0]
    if above.size == 0:
        return np.nan, "none"
    j = int(above.max())
    if j == len(f) - 1:
        return float(d[-1]), "edge"
    f0, f1 = f[j], f[j + 1]
    return float(d[j] + (f0 - level) / (f0 - f1) * (d[j + 1] - d[j])), "ok"


def sides(line, N):
    """(right, left) halves of an x-line about x = 0.5 as (d, values), d = |x - 0.5| increasing outward."""
    x = cell_centres(N)
    r, l_ = x > 0.5, x < 0.5
    return (x[r] - 0.5, line[r]), ((0.5 - x[l_])[::-1], line[l_][::-1])


def z_plane(f):
    N = f.shape[2]
    m = N // 2
    return 0.5 * (f[:, :, m - 1] + f[:, :, m]) if N % 2 == 0 else f[:, :, m]


def geom_kind(ph):
    return {"BLOBS": "shock_blobs", "BLOBS_cold": "shock_clouds"}.get(ph["family"], ph["geometry"])


def geometry_row(ph, rho, v, p, T, t):
    """geometry columns of P3_DESIGN sec. 4 (+ side values for the slab); flags returned separately."""
    N, dx = ph["N"], ph["dx"]
    kind = geom_kind(ph)
    g, flags = {}, {}
    if kind == "periodic_3d":
        h = N // 2
        c8 = (slice(h - 1, h + 1),) * 3
        g["c8_T"], g["c8_rho"] = float(T[c8].mean()), float(rho[c8].mean())
        g["T_rms"] = float(np.sqrt(np.mean((T - T.mean()) ** 2)))
        g["T_contrast"] = float(T.max() - T.min())
    elif kind == "planar_x":
        Tm, pm, rm = T.mean(axis=(1, 2)), p.mean(axis=(1, 2)), rho.mean(axis=(1, 2))
        lvl_T = ph["diag"]["T_front"]
        lvl_p = 2.0 * ph["p_bg"]
        for q, line, lvl in (("x_T", Tm, lvl_T), ("x_s", pm, lvl_p)):
            (dr, fr), (dl, fl) = sides(line, N)
            vr, flr = outer_crossing(dr, fr, lvl)
            vl, fll = outer_crossing(dl, fl, lvl)
            g[f"{q}_right"], g[f"{q}_left"] = vr, vl
            g[q] = 0.5 * (vr + vl)                                     # NaN if either side has no crossing
            flags[q] = (flr, fll)
        grad = ddx_periodic(rm, 0, dx)                                 # d<rho>/dx at cell centres
        (dr, gr), (dl, gl) = sides(grad, N)
        # d<rho>/d|x-0.5| = +d/dx on the right, -d/dx on the left; the shock is the max of -d<rho>/d|x-0.5|
        xr = float(dr[int(np.argmax(-gr))])
        xl = float(dl[int(np.argmax(gl))])
        g["x_s_grad"] = 0.5 * (xr + xl)
        g["planarity"] = float(np.max(rho.std(axis=(1, 2)) / rho.mean(axis=(1, 2))))
    elif kind == "shear_y":
        q = ph["diag"]
        um, Tm = v[0].mean(axis=(0, 2)), T.mean(axis=(0, 2))
        g["theta"] = float(np.sum(0.25 - (um / q["dU"]) ** 2) * dx / 2.0)
        g["theta_T"] = float(np.sum((Tm - q["Tc"]) * (q["Th"] - Tm) / (q["Th"] - q["Tc"]) ** 2) * dx / 2.0)
        g["v_rms"] = float(np.sqrt(np.mean(v[1] ** 2)))
        g["T_contrast_y"] = float(Tm.max() - Tm.min())
    elif kind == "shock_blobs":
        pm = p.mean(axis=(1, 2))
        dp = np.abs(ddx_periodic(pm, 0, dx))
        xs = float(cell_centres(N)[int(np.argmax(dp))])
        g["x_s"] = xs if t < ph["diag"]["t_wrap"] else np.nan         # null after the first wrap (sec. 4)
        g["V_hot"] = float(np.count_nonzero(T > ph["diag"]["T_hot"]) * dx ** 3)
        g["T_max_blob"] = float(T.max())
    elif kind == "shock_clouds":
        pm = p.mean(axis=(1, 2))
        dp = np.abs(ddx_periodic(pm, 0, dx))
        xs = float(cell_centres(N)[int(np.argmax(dp))])
        g["x_s"] = xs if t < ph["diag"]["t_wrap"] else np.nan         # null after the first wrap (sec. 4/7)
        cold = T < ph["diag"]["T_cold"]
        g["V_cold"] = float(np.count_nonzero(cold) * dx ** 3)
        g["M_cold"] = float(np.sum(rho[cold]) * dx ** 3)
        g["T_min_cloud"] = float(T.min())
    return g, flags


def write_profile(path, ph, rho, v, p, T, vmag):
    N = ph["N"]
    x = cell_centres(N)
    kind = ph["geometry"]
    if kind == "planar_x":
        cols = [x, rho.mean(axis=(1, 2)), p.mean(axis=(1, 2)), T.mean(axis=(1, 2)), v[0].mean(axis=(1, 2))]
    elif kind == "shear_y":
        cols = [x, rho.mean(axis=(0, 2)), T.mean(axis=(0, 2)), v[0].mean(axis=(0, 2)),
                np.sqrt(np.mean(v[1] ** 2, axis=(0, 2)))]
    else:
        j = N // 2
        cols = [x, T[:, j, j], rho[:, j, j], vmag[:, j, j]]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(PROFILE_COLS[kind])
        for i in range(N):
            w.writerow([repr(float(c[i])) for c in cols])
    return cols


# ============================================================================= per-output physics
def primitives(cons, ph):
    rho = cons[0]
    v = cons[1:4] / rho
    ke = 0.5 * rho * np.sum(v ** 2, axis=0)
    p = (ph["gamma"] - 1.0) * (cons[4] - ke)
    T = p / (rho * ph["R"])
    return rho, v, p, T, ke


def output_row(t, cons, ph):
    row = {}
    if not np.all(np.isfinite(cons)):
        return {"status": "nonfinite"}, None, {}
    rho, v, p, T, ke = primitives(cons, ph)
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(T))):
        return {"status": "nonfinite"}, None, {}
    if rho.min() <= 0.0 or p.min() <= 0.0:
        return {"status": "nonpositive", "min_rho": float(rho.min()), "min_p": float(p.min())}, None, {}
    N, dx, CFL = ph["N"], ph["dx"], ph["CFL"]
    g, R = ph["gamma"], ph["R"]
    vol = dx ** 3
    c = np.sqrt(g * R * T)
    vmag = np.sqrt(np.sum(v ** 2, axis=0))
    kap = kappa_of(T, ph["kappa0"], ph["kappa_exp"])
    a_cv = kap / (rho * ph["cv"])
    a_cp = kap / (rho * ph["cp"])
    suc = np.sum(np.abs(v), axis=0) + 3.0 * c
    vc = vmag + c
    row["status"] = "ok"
    # --- 1. stiffness
    row["max_alpha_cv"], row["max_alpha_cp"] = float(a_cv.max()), float(a_cp.max())
    row["lambda_diff_cv"] = 12.0 * row["max_alpha_cv"] / dx ** 2
    row["lambda_diff_cp"] = 12.0 * row["max_alpha_cp"] / dx ** 2
    row["lambda_ac_axissum"] = float(suc.max()) / dx
    row["lambda_ac_3vmag"] = 3.0 * float(vc.max()) / dx
    for k in ("cv", "cp"):
        row[f"ratio_{k}_over_ac_3vmag"] = row[f"lambda_diff_{k}"] / row["lambda_ac_3vmag"]
        row[f"ratio_{k}_over_ac_axissum"] = row[f"lambda_diff_{k}"] / row["lambda_ac_axissum"]
    i = np.unravel_index(int(np.argmax(a_cv)), a_cv.shape)
    xc = cell_centres(N)
    row["x_alpha_cv_max"], row["y_alpha_cv_max"], row["z_alpha_cv_max"] = (float(xc[k]) for k in i)
    row["rho_at_alpha_cv_max"], row["T_at_alpha_cv_max"] = float(rho[i]), float(T[i])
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
    row["max_T"], row["min_T"] = float(T.max()), float(T.min())
    row["min_rho"], row["max_rho"] = float(rho.min()), float(rho.max())
    row["min_p"], row["max_p"] = float(p.min()), float(p.max())
    row["E_thermal"] = float(np.sum(p) / (g - 1.0) * vol)
    row["E_kinetic"] = float(np.sum(ke) * vol)
    row["E_total"] = float(np.sum(cons[4]) * vol)
    row["identity_relerr_Eth_plus_Ek_vs_Etot"] = abs(row["E_thermal"] + row["E_kinetic"] - row["E_total"]) \
        / abs(row["E_total"])
    # --- 4. conservation raw sums
    row["mass"] = float(np.sum(rho) * vol)
    row["momx"], row["momy"], row["momz"] = (float(np.sum(cons[k]) * vol) for k in (1, 2, 3))
    row["enstrophy"] = enstrophy_of(v, dx)
    geo, flags = geometry_row(ph, rho, v, p, T, t)
    row.update(geo)
    return row, (rho, v, p, T, vmag), flags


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
    """slice plane z = 0.5; f2d indexed [x, y]; raw units, data range, no text beyond axes + colorbar."""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    lo, hi = float(f2d.min()), float(f2d.max())
    if hi == lo:
        lo, hi = lo - 0.5 * max(abs(lo), 1e-300), hi + 0.5 * max(abs(hi), 1e-300)
    im = ax.imshow(f2d.T, origin="lower", extent=[0, 1, 0, 1], cmap="seismic",
                   interpolation=FIELD_INTERPOLATION, aspect="equal", vmin=lo, vmax=hi)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax)
    _save(fig, path)


def _col(rows, k):
    return np.array([r.get(k, np.nan) if r.get(k) is not None else np.nan for r in rows], dtype=np.float64)


def _stride(n, cap=200000):
    return max(1, n // cap)


def plot_timeseries(out, rows, steps, ph):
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

    fig, ax = plt.subplots(figsize=(6, 4))
    y = _col(rows, "max_mach")
    ax.plot(t, y, marker=".")
    ax.set_xlabel("t")
    ax.set_ylabel("max Mach")
    _save(fig, os.path.join(out, "ts_max_mach.png"))

    gcols = GEOM_COLS[geom_kind(ph)] + ["enstrophy", "E_kin_over_E_kin0"]
    fig, axs = plt.subplots(len(gcols), 1, figsize=(6, 1.8 * len(gcols)), sharex=True)
    for a, k in zip(axs, gcols):
        y = _col(rows, k)
        a.plot(t, y, marker=".", lw=1)
        a.set_ylabel(k)
    axs[-1].set_xlabel("t")
    _save(fig, os.path.join(out, "ts_geometry.png"))

    n = len(steps["step"])
    if n == 0:
        return
    s = _stride(n)
    st = steps["step"][::s]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(st, steps["dt_used"][::s], lw=1, label="dt_used")
    for k in ("dtlim_acoustic", "dtlim_viscous", "dtlim_heat_cp"):
        ax.plot(st + 1, steps[k][::s], lw=1, label=k)          # next-step limits plotted at step + 1
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("dt")
    ax.legend()
    _save(fig, os.path.join(out, "ts_dt_steps.png"))

    fig, axs = plt.subplots(3, 1, figsize=(6, 8), sharex=True)
    for a, k, lab in zip(axs, ("max_T", "min_rho", "max_alpha_cv"), ("max T", "min rho", "max alpha_cv")):
        y = steps[k][::s]
        ok = np.isfinite(y) & (y > 0)
        a.plot(st[ok], y[ok], lw=1)
        a.set_yscale("log")
        a.set_ylabel(lab)
    axs[-1].set_xlabel("step")
    _save(fig, os.path.join(out, "ts_state_steps.png"))


def plot_profiles(out, prof, kind):
    names = PROFILE_COLS[kind]
    fig, axs = plt.subplots(len(names) - 1, 1, figsize=(6, 2.0 * (len(names) - 1)), sharex=True)
    for tlab, cols in prof:
        for a, nm, c in zip(axs, names[1:], cols[1:]):
            a.plot(cols[0], c, lw=1, label=tlab)
            a.set_ylabel(nm)
    axs[0].legend()
    axs[-1].set_xlabel(names[0])
    _save(fig, os.path.join(out, "profiles.png"))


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


def selection_block(ok_rows, ph, meta, ns, complete):
    """P3_DESIGN sec. 2 quantities, scaled to 64^3: ratio64_est = (64/N) ratio_N, steps128_est = (128/N)^2 steps_N."""
    N = ph["N"]
    rows = [r for r in ok_rows if r["t"] > 0.0]
    f = 64.0 / N
    r64 = np.array([f * r["ratio_cv_over_ac_3vmag"] for r in rows])
    mach = np.array([r["max_mach"] for r in rows])
    blk = {"scaling": f"ratio64_est = {f:g} x ratio_cv_over_ac_3vmag(N={N}); steps128_est = {(128 / N) ** 2:g} x "
                      f"steps(N={N})", "n_outputs_t_gt_0": len(rows), "run_complete_to_t_end": complete}
    if not rows:
        blk.update(in_band=np.nan, moves=None, steps128_est=np.nan, PASS=None)
        return blk
    r0 = [r for r in ok_rows if r["t"] == 0.0]
    blk["ratio64_est"] = {"t0": f * r0[0]["ratio_cv_over_ac_3vmag"] if r0 else np.nan,
                          "min": float(r64.min()), "median": float(np.median(r64)), "max": float(r64.max()),
                          "at_last_output": {"t": rows[-1]["t"], "value": float(r64[-1])}}
    blk["in_band"] = float(np.mean((r64 >= 5.0) & (r64 <= 100.0)))
    blk["max_mach_over_t_gt_0"] = float(mach.max())
    blk["max_mach_at_last_output"] = float(mach[-1])
    blk["moves"] = bool(mach.max() >= 0.3)
    blk["steps_N"] = ns
    blk["steps128_est"] = float((128.0 / N) ** 2 * ns)
    if complete:
        blk["PASS"] = bool(blk["in_band"] >= 0.5 and blk["moves"] and blk["steps128_est"] <= 120000)
    else:
        blk["PASS"] = None
        blk["note"] = "run did not reach t_end: PASS not evaluated (L026: never default to pass)"
    return blk


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-root", default=None,
                    help="write tables/ and plots/lane_diagnostics_png/ under this dir instead of <run-dir>")
    args = ap.parse_args()
    run_dir = resolve_run_dir(args.run_dir)
    out_root = run_dir if args.out_root is None else resolve_run_dir(args.out_root)
    out = os.path.join(out_root, "tables")
    png_out = os.path.join(out_root, "plots", "lane_diagnostics_png")
    os.makedirs(out, exist_ok=True)
    os.makedirs(png_out, exist_ok=True)

    meta = load_meta(run_dir)
    sp = p3_cases.spec(meta["family"], meta["try"])
    CFL, cfl_src = load_cfl()
    N = meta["N"]
    ph = dict(meta, N=N, dx=1.0 / N, CFL=CFL, geometry=sp["geometry"], diag=sp["diag"])
    steps = load_steps(run_dir)
    walls = load_walls(run_dir)
    timing_p = os.path.join(run_dir, "tables", "timing.json")
    timing = load_json(timing_p) if os.path.exists(timing_p) else {}
    snaps = list_snapshots(run_dir)
    h5_dir, h5_src = find_h5_dir(run_dir, meta)
    h5_index = index_h5(h5_dir)
    notes, checks = [], []
    ic_ana = p3_cases.ic_on_grid(meta["family"], N)
    if ph["geometry"] == "planar_x" and meta["family"] not in ("BLOBS", "BLOBS_cold"):
        # background pressure: plane average at the cell nearest x = 0 of the t = 0 output (cross-checked vs p3_cases)
        t_first, f_first, _ = snaps[0]
        if abs(t_first) > 1e-14:
            raise RuntimeError("planar_x slab needs the t = 0 snapshot for p_bg")
        c0 = np.load(f_first)
        ph["p_bg"] = float(primitives(c0, ph)[2].mean(axis=(1, 2))[0])
        checks.append(check("p_bg (t=0 snapshot, x-plane nearest 0) vs p3_cases IC", relerr(ph["p_bg"],
                            float(ic_ana["p"][0].mean())), 1e-12, "plane i = 0 at t = 0"))

    checks.append(check("cv == R/(gamma-1)", relerr(meta["cv"], meta["R"] / (meta["gamma"] - 1.0)), 1e-12,
                        "run_meta constants"))
    checks.append(check("cp == gamma*cv", relerr(meta["cp"], meta["gamma"] * meta["cv"]), 1e-12, "run_meta constants"))
    fdc = meta["first_dt_check"]
    exp_lim = p3_cases.dt_limits(ic_ana, N, meta["kappa0"], cfl=CFL)
    checks.append(check("run_meta dt0 vs dt formula on the numpy IC (p3_cases)", relerr(meta["dt0"], exp_lim["dt"]),
                        1e-10, "t=0, all N^3 cells (numpy IC at cell centres)"))
    if fdc is not None:
        checks.append(check("run_pilot first_dt_check expected dt vs this recompute",
                            relerr(float(fdc["expected_numpy_ic"]["dt"]), exp_lim["dt"]), 1e-14, "numpy IC"))

    times = [t for t, _, _ in snaps]
    t_end = float(json.load(open(os.path.join(run_dir, "setup", "run_meta.json")))["t_end"])   # the run's own horizon
    prof_targets = {"t0": 0.0, "early": 0.1 * t_end, "middle": 0.5 * t_end, "end": times[-1]}
    want_prof = {lab: nearest(times, tt) for lab, tt in prof_targets.items()}
    ns = len(steps["t"])
    kind = geom_kind(ph)
    csv_cols = GENERIC_COLS + GEOM_COLS[kind] + H5_COLS

    rows, nonfinite, prof, flag_log = [], [], [], []
    prev_t = -np.inf
    for k, (t, path, tsrc) in enumerate(snaps):
        cons = np.load(path)
        assert cons.shape == (5, N, N, N), (cons.shape, path)
        cons = cons.astype(np.float64, copy=False)
        row, prim, flags = output_row(t, cons, ph)
        row["t"] = t
        if flags:
            flag_log.append({"t": t, **{q: list(v) for q, v in flags.items()}})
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
        rho, v, p, T, vmag = prim
        th, hf = h5_for_time(h5_index, t)
        row["h5_found"] = hf is not None
        row["h5_has_T"] = False
        if hf is not None:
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
        if abs(t) <= tol:                                          # (iii) t=0 snapshot vs the numpy IC
            for nm, f in (("rho", rho), ("u", v[0]), ("v", v[1]), ("w", v[2]), ("p", p), ("T", T)):
                scale = float(np.max(np.abs(ic_ana[nm])))
                dmax = float(np.max(np.abs(f - ic_ana[nm])))
                checks.append(check(f"t=0 snapshot {nm} vs p3_cases numpy IC (max abs / max|IC|; abs if IC == 0)",
                                    dmax / scale if scale > 0 else dmax, TOL_IC, "t=0, all N^3 cells"))
        for lab, i in want_prof.items():
            if i == k:
                cols = write_profile(os.path.join(out, f"profiles_t{t:.4f}.csv"), ph, rho, v, p, T, vmag)
                prof.append((f"t={t:.3g}", cols))
                for nm, f in (("T", T), ("rho", rho), ("p", p), ("vmag", vmag)):
                    plot_slice(z_plane(f), os.path.join(png_out, f"slice_{nm}_t{t:.4f}.png"))
        rows.append(row)
        print(f"t={t:.6f} steps={row['cum_steps']} ratio_cv={row['ratio_cv_over_ac_3vmag']:.4g} "
              f"mach={row['max_mach']:.3g} bind={row['binding_field']} "
              f"dt_rel_err(vs dt_next)={row['relerr_field_vs_dt_next']:.2e}", flush=True)

    ok_rows = [r for r in rows if r["status"] == "ok"]
    ref = rows[0] if rows and rows[0]["status"] == "ok" and rows[0]["t"] == 0.0 else None
    for r in rows:
        if ref is None or r["status"] != "ok":
            continue
        r["mass_rel"] = (r["mass"] - ref["mass"]) / ref["mass"]
        for a in "xyz":
            r[f"mom{a}_over_mass0"] = (r[f"mom{a}"] - ref[f"mom{a}"]) / ref["mass"]
        r["E_total_rel"] = (r["E_total"] - ref["E_total"]) / ref["E_total"]
        r["E_kin_over_E_kin0"] = r["E_kinetic"] / ref["E_kinetic"] if ref["E_kinetic"] != 0.0 else np.nan  # L016
    write_csv(os.path.join(out, "diagnostics.csv"), rows, csv_cols)
    plot_timeseries(png_out, rows, steps, ph)
    if prof:
        plot_profiles(png_out, prof, ph["geometry"])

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
        checks.append(check("identity E_thermal + E_kinetic == sum E (rel)", r["identity_relerr_Eth_plus_Ek_vs_Etot"],
                            1e-12, pop, {"note": "identity by construction of p (round-off only)"}))
    if ok_rows and ok_rows[0]["t"] == 0.0:
        for q in ("acoustic", "viscous", "heat_cp", "heat_cv"):
            checks.append(check(f"t=0 field dt_{q} vs run_meta limits_t0", relerr(ok_rows[0][f"dt_{q}"],
                                                                                  meta["limits_t0"][q]),
                                TOL_DT, "t=0, all N^3 cells"))
    wv_all = [walls[int(s)] for s in steps["step"] if int(s) >= 10 and int(s) in walls] if ns else []
    wall_mean = float(np.mean(wv_all)) if wv_all else np.nan
    if timing.get("wall_step_s_mean_step_ge10") is not None:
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
    bind_counts_steps = {b: int(np.count_nonzero(steps["binding_next"] == b)) for b in ("acoustic", "viscous", "heat_cp")} \
        if ns else {}
    bind_counts_outputs = {b: int(sum(1 for r in ok_rows if r["binding_field"] == b))
                           for b in ("acoustic", "viscous", "heat_cp")}
    lim_int = float(np.nansum(steps["n_interp_lim"])) if ns else 0.0
    lim_flx = float(np.nansum(steps["n_flux_lim"])) if ns else 0.0
    last = ok_rows[-1] if ok_rows else None
    complete = bool(meta["status"] == "ok" and np.isfinite(meta["t_final"]) and meta["t_final"] >= t_end * (1 - 1e-9))
    rel_cols = ("mass_rel", "momx_over_mass0", "momy_over_mass0", "momz_over_mass0", "E_total_rel")
    cons_max = {c: float(np.nanmax(np.abs(_col(ok_rows, c)))) if ok_rows else np.nan for c in rel_cols}

    extra = {}
    if meta["family"] in ("SLAB_iso", "SLAB_pres"):
        # shocks meet at x = 0 (== 1) when the pressure-jump half-width x_s reaches the last cell (flag 'edge')
        edge_t = [f["t"] for f in flag_log if "edge" in f.get("x_s", [])]
        xs = [(r["t"], r["x_s"]) for r in ok_rows if np.isfinite(r.get("x_s", np.nan))]
        est = np.nan
        ok_pts = [(t, x) for t, x in xs if x < 0.5 - 0.5 / N - 1e-12]
        if len(ok_pts) >= 2:
            (t1, x1), (t2, x2) = ok_pts[-2], ok_pts[-1]
            if x2 > x1:
                est = t2 + (0.5 - x2) * (t2 - t1) / (x2 - x1)
        extra["slab_shock_meeting"] = {
            "first_output_with_x_s_edge": edge_t[0] if edge_t else None,
            "linear_extrapolation_of_last_two_interior_x_s_to_0.5": est,
            "x_s_last_output": last.get("x_s") if last else None,
            "t_end_must_shrink": bool(edge_t) and edge_t[0] <= t_end + 1e-12,
            "definition": "x_s = mean over both sides of the outermost |x-0.5| with <p>_yz >= 2 p_bg; 'edge' = the "
                          "last cell (|x-0.5| = 0.5 - dx/2) is still >= 2 p_bg, i.e. the two pressure jumps have met at x = 0"}
    if meta["family"] == "BLOBS_cold":
        xs = [(r["t"], r["x_s"]) for r in ok_rows if np.isfinite(r.get("x_s", np.nan))]
        x_hit = p3_cases.BLOBS_COLD["centres"][0][0] - p3_cases.BLOBS_COLD["rb"]     # left edge of cloud 1: 0.37
        t_hit = np.nan
        for (t1, x1), (t2, x2) in zip(xs[:-1], xs[1:]):
            if x1 < x_hit <= x2:
                t_hit = t1 + (x_hit - x1) * (t2 - t1) / (x2 - x1)
                break
        m0 = ok_rows[0].get("M_cold") if ok_rows and ok_rows[0]["t"] == 0.0 else None
        extra["clouds"] = {
            "shock_reaches_cloud1_left_edge_x0.37_interp_from_x_s": t_hit,
            "shock_reaches_cloud1_nominal_(0.37-0.3)/W": (x_hit - p3_cases.BLOBS_COLD["x_slab"][1]) / p3_cases.BLOBS_COLD["Ms"],
            "M_cold_t0": m0 if m0 is not None else np.nan,
            "M_cold_history": [{"t": r["t"], "M_cold": r["M_cold"], "V_cold": r["V_cold"]} for r in ok_rows],
            "population": "cells with T < 0.6 (all N^3 cells)"}
    if meta["family"] == "BLOBS" and ns:
        below = np.nonzero(steps["max_T"] < ph["diag"]["T_hot"])[0]
        xs = [(r["t"], r["x_s"]) for r in ok_rows if np.isfinite(r.get("x_s", np.nan))]
        x_hit = p3_cases.BLOBS["centres"][0][0] - p3_cases.BLOBS["rb"]           # left edge of blob 1: 0.37
        t_hit = np.nan
        for (t1, x1), (t2, x2) in zip(xs[:-1], xs[1:]):
            if x1 < x_hit <= x2:
                t_hit = t1 + (x_hit - x1) * (t2 - t1) / (x2 - x1)
                break
        extra["blobs_evaporation"] = {
            "first_step_t_max_T_below_3": float(steps["t"][below[0]]) if below.size else np.nan,
            "first_step_index_max_T_below_3": int(steps["step"][below[0]]) if below.size else None,
            "shock_reaches_blob1_left_edge_x0.37_interp_from_x_s": t_hit,
            "shock_reaches_blob1_nominal_(0.37-0.3)/W": (x_hit - p3_cases.BLOBS["x_slab"][1]) / p3_cases.BLOBS["Ms"],
            "population": "max T over all cells from steps.csv (post-step state, every step)"}

    conventions = {
        "population": "all N^3 interior cells for every field max/min/sum unless stated",
        "primitives": "from conservative npy: v=m/rho, p=(gamma-1)(E-0.5 rho|v|^2), T=p/(rho R), c=sqrt(gamma R T)",
        "lambda_ac_axissum": "max over cells of sum_i(|v_i|+c) / dx",
        "lambda_ac_3vmag": "3*max over cells of (|v|+c) / dx (primary ratio denominator)",
        "lambda_diff": f"12*max(alpha)/dx^2, alpha_cv=kappa0 T^{ph['kappa_exp']}/(rho c_v), alpha_cp=.../(rho c_p)",
        "xyz_alpha_cv_max": "cell-centre coordinates of the max alpha_cv cell",
        "dt_limits": "CFL*dx/max sum_i(|v_i|+c); CFL*(3/14)dx^2/max(mu/rho); CFL*0.1dx^2/max(alpha_cp|cv); "
                     "binding = argmin over (acoustic, viscous, heat_cp)",
        "dt_next_matching": "snapshot t_k matched to the steps.csv row s with |t_s-t_k|<=1e-12*max(1,t_k)",
        "energies": "sum*dx^3; E_thermal=sum p/(gamma-1); E_kinetic=sum 0.5 rho|v|^2; E_total=sum E",
        "conservation": "relative to the t=0 output: mass_rel, mom_i change / mass0, E_total_rel",
        "enstrophy": "sum over cells of |curl v|^2 dx^3, curl by 2nd-order central differences with periodic wrap",
        "E_kin_over_E_kin0": "E_kinetic / E_kinetic(t=0); null if E_kinetic(t=0) = 0 (L016)",
        "c8_T, c8_rho": "means over the 8 cells touching (0.5,0.5,0.5) (indices N/2-1, N/2 per axis)",
        "T_rms": "rms over all cells of T - <T>", "T_contrast": "max T - min T",
        "x_T": "planar_x: mean over the two sides of x = 0.5 of the outermost |x-0.5| with <T>_yz >= 100 T0 (T0 = 1e-3), "
               "linear interpolation to the level; right/left side values in x_T_right/x_T_left; null if a side "
               "never reaches the level; 'edge' (= 0.5-dx/2) if still above at the last cell",
        "x_s": ("planar_x slab: same construction on <p>_yz >= 2 p_bg, p_bg = <p>_yz of the plane nearest x = 0 at "
                "t = 0" if meta["family"] not in ("BLOBS", "BLOBS_cold") else
                "shock_blobs: x (cell centre) of max |d<p>_yz/dx| (periodic central difference); null for t >= 0.35 "
                "(first wrap of the Mach-2 shock)"),
        "x_s_grad": "planar_x slab: mean over sides of argmax_{|x-0.5|} of -d<rho>_yz/d|x-0.5| (cell centres)",
        "planarity": "max over x of std_yz(rho)/mean_yz(rho)",
        "theta": "shear_y: int (1/4 - (<u>_xz/dU)^2) dy / 2 (midpoint sum over cell centres)",
        "theta_T": "shear_y: int (<T>_xz-Tc)(Th-<T>_xz)/(Th-Tc)^2 dy / 2",
        "v_rms": "rms of v over all cells", "T_contrast_y": "max_y <T>_xz - min_y <T>_xz",
        "V_hot": "volume (cell count dx^3) with T > 3", "T_max_blob": "max T over all cells",
        "V_cold": "shock_clouds: volume (cell count dx^3) with T < 0.6", "M_cold": "shock_clouds: sum rho dx^3 over cells with T < 0.6",
        "T_min_cloud": "shock_clouds: min T over all cells",
        "profiles": "tables/profiles_t<t>.csv at the outputs nearest t = 0, 0.1 t_end, 0.5 t_end and the last output; "
                    "planar_x: plane averages over (y,z) vs x; shear_y: averages over (x,z) vs y (v_rms_xz = rms of v); "
                    "periodic_3d: values along the cell-centre line j = k = N/2 (y = z = 0.5 + dx/2) vs x",
        "slices": "z = 0.5 plane: mean of planes k = N/2-1 and N/2; cmap seismic, vmin/vmax = data range, raw units, "
                  "imshow interpolation gaussian",
        "selection_32": "P3_DESIGN sec. 2: in_band = fraction of outputs t>0 with 5 <= ratio64_est <= 100; moves = "
                        "max over outputs t>0 of max Mach >= 0.3; PASS = in_band>=0.5 and moves and steps128_est<=120000",
    }
    summary = {
        "lane": meta["lane"], "family": meta["family"], "try": meta["try"], "case": sp["case"], "N": N,
        "commit": meta["commit"], "run_dir": run_dir, "geometry": ph["geometry"], "geometry_columns": kind,
        "status": meta["status"], "t_end_design": t_end, "t_final": meta["t_final"], "complete": complete,
        "n_steps_steps_csv": ns, "n_outputs": len(snaps), "n_outputs_finite": len(ok_rows), "output_times": times,
        "nonfinite_outputs": nonfinite, "h5_dir": h5_dir, "h5_dir_source": h5_src, "n_h5_indexed": len(h5_index),
        "segments": meta["segments"],
        "physics": {k: ph[k] for k in ("gamma", "R", "cv", "cp", "mu", "kappa0", "kappa_exp", "kappa_str", "CFL", "dx")},
        "p_bg": ph.get("p_bg"), "cfl_source": cfl_src, "positivity_block_run_meta": meta["positivity"],
        "conventions": conventions,
        "first_dt": {"run_meta_dt0": meta["dt0"], "steps_row0_dt_used": float(steps["dt_used"][0]) if ns else np.nan,
                     "expected_numpy_ic": exp_lim, "rel_dev_dt0_vs_expected": relerr(meta["dt0"], exp_lim["dt"])},
        "lambda_ratio_cv_over_ac_3vmag": {
            "t0": ok_rows[0]["ratio_cv_over_ac_3vmag"] if ok_rows else np.nan,
            "last_output": {"t": last["t"], "value": last["ratio_cv_over_ac_3vmag"]} if last else None,
            "max_over_outputs": best("ratio_cv_over_ac_3vmag", max),
            "min_over_outputs": best("ratio_cv_over_ac_3vmag", min),
            "population": "per output: max over all cells of each rate (the two maxima may sit in different cells)"},
        "selection_32": selection_block(ok_rows, ph, meta, ns, complete),
        "binding_transitions_steps_csv": trans,
        "binding_counts_steps_csv": bind_counts_steps, "binding_counts_outputs": bind_counts_outputs,
        "max_mach_over_outputs": best("max_mach", max),
        "max_T_over_outputs": best("max_T", max),
        "max_T_over_steps_post_step_state": float(np.nanmax(steps["max_T"])) if ns else np.nan,
        "min_rho_over_outputs": best("min_rho", min),
        "min_p_over_outputs": best("min_p", min),
        "min_p_over_rk_stages_all_steps": float(np.nanmin(steps["min_p_stages"])) if ns else np.nan,
        "min_rho_over_rk_stages_all_steps": float(np.nanmin(steps["min_rho_stages"])) if ns else np.nan,
        "conservation_max_abs_over_outputs": cons_max,
        "limiters": {"n_interp_lim_total": lim_int, "n_flux_lim_total": lim_flx,
                     "all_zero_throughout": bool(lim_int == 0 and lim_flx == 0),
                     "population": "all steps.csv rows, summed over the 3 RK stages"},
        "wall_step_s_mean_step_ge10": wall_mean, "wall_rows_step_ge10": len(wv_all),
        "timing_json": {k: timing.get(k) for k in ("t_f_ms_mean", "t_f_ms_std", "t_f_ms_min", "snapshot_t",
                                                   "wall_step_s_mean_step_ge10", "n_steps", "t_final", "status")},
        "front_flags": flag_log,
        "profile_outputs": {lab: times[i] for lab, i in want_prof.items()},
        **extra,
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
